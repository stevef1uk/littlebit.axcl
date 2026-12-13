import json
import sys
import threading
import unittest
from pathlib import Path
from unittest.mock import patch
from urllib.request import Request, urlopen

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "results"))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "server"))
import cpu_server
import cpu7b_http_overlap_20261213 as streaming
import cpu7b_npu_draft_proto_20261211 as original
from cpu7b_cpu_prefill_overlap_20261212 import prefill
from test_npu_draft_proto_20261211 import FakeDraft
from test_parallel_prefill_20261211 import QueuedTarget


class StreamingTests(unittest.TestCase):
    def test_streaming_matches_original_for_acceptance_rejection_and_stop(self):
        for concurrent in (False, True):
            for step, stop in ((1, None), (2, None), (1, 12)):
                with self.subTest(concurrent=concurrent, step=step, stop=stop):
                    target = QueuedTarget()
                    target.stop_at = stop
                    reference_target = QueuedTarget()
                    reference_target.stop_at = stop
                    expected, _ = original.generate(
                        reference_target, FakeDraft(step=step, stop_at=stop), [9], 8,
                        prefill_fn=lambda c, d, p: prefill(c, d, p, concurrent=concurrent),
                    )
                    chunks = []
                    output, stats = streaming.generate_stream(
                        target, FakeDraft(step=step, stop_at=stop), [9], 8,
                        concurrent, chunks.append,
                    )
                    self.assertEqual(chunks, expected)
                    self.assertEqual(output, expected)
                    self.assertGreaterEqual(stats["prefill_wall_seconds"], 0)

    def test_tokens_are_delivered_during_decode_not_after_completion(self):
        chunks = []

        class Target(QueuedTarget):
            def batch(self, *args):
                if not chunks:
                    raise AssertionError("first token was not delivered before decode")
                return super().batch(*args)

        class Draft(FakeDraft):
            def __init__(self):
                super().__init__()
                self.calls = 0

            def decode(self, token):
                self.calls += 1
                if self.calls > 4 and len(chunks) <= 1:
                    raise AssertionError("intermediate tokens were buffered")
                return super().decode(token)

        output, _ = streaming.generate_stream(Target(), Draft(), [9], 12, True, chunks.append)
        self.assertEqual(chunks, output)
        self.assertEqual(len(output), 12)


class HttpStreamingTests(unittest.TestCase):
    def test_http_first_delta_is_delivered_before_generation_finishes(self):
        source = """
import sys
print('READY {"mode":"speculative","max_context":512}', flush=True)
for line in sys.stdin:
    if line.strip() == "QUIT":
        print("BYE", flush=True)
        break
    print("CHUNK 3", flush=True)
    if sys.stdin.readline().strip() != "CONTINUE":
        raise RuntimeError("missing continuation")
    print("CHUNK 4", flush=True)
    print('DONE {"prompt_tokens":2,"completion_tokens":2}', flush=True)
"""

        class FakeTokenizer:
            def encode(self, text, add_special_tokens=True):
                return type("Encoding", (), {"ids": [1, 2]})()

            def decode(self, tokens, skip_special_tokens=True):
                return "".join({3: "A", 4: "B"}[token] for token in tokens)

        with patch.object(cpu_server.Tokenizer, "from_file", return_value=FakeTokenizer()):
            worker = cpu_server.WorkerClient(
                None, None, "unused", None, None, command=[sys.executable, "-u", "-c", source]
            )
        ref = [None]
        server = cpu_server.ReusableThreadingHTTPServer(
            ("127.0.0.1", 0), cpu_server.make_handler(worker, ref, "", "test-model")
        )
        ref[0] = server
        thread = threading.Thread(target=server.serve_forever)
        thread.start()
        continued = False
        try:
            body = json.dumps({"prompt": "test", "max_tokens": 2, "stream": True}).encode()
            req = Request(f"http://127.0.0.1:{server.server_port}/v1/chat/completions",
                          data=body, headers={"Content-Type": "application/json"})
            contents = []
            with urlopen(req, timeout=5) as response:
                for raw in response:
                    line = raw.decode().strip()
                    if not line.startswith("data: "):
                        continue
                    data = line[6:]
                    if data == "[DONE]":
                        break
                    event = json.loads(data)
                    delta = event["choices"][0]["delta"].get("content", "")
                    if delta:
                        contents.append(delta)
                        if not continued:
                            self.assertEqual(delta, "A")
                            worker.proc.stdin.write("CONTINUE\n")
                            worker.proc.stdin.flush()
                            continued = True
            self.assertEqual(contents, ["A", "B"])
        finally:
            if not continued:
                worker.proc.stdin.write("CONTINUE\n")
                worker.proc.stdin.flush()
            server.shutdown()
            thread.join()
            server.server_close()
            worker.shutdown()
            worker.proc.stdin.close()
            worker.proc.stdout.close()


if __name__ == "__main__":
    unittest.main()
