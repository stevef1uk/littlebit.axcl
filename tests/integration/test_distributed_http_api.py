#!/usr/bin/env python3
"""HTTP and coordinator-protocol coverage without hardware."""

import json
from pathlib import Path
import sys
import threading
import unittest
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.request import Request, urlopen

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "server"))
import cpu_server


FAKE_COORDINATOR = r"""
import json
import sys
print('READY {"mode":"matched_drafts","max_context":512}', flush=True)
for line in sys.stdin:
    parts = line.split()
    if parts == ["QUIT"]:
        print("BYE", flush=True)
        break
    if parts != ["GEN", "npu", "8", "1", "2"]:
        print("ERROR unexpected command: " + line.strip(), flush=True)
        continue
    print("CHUNK 3 4", flush=True)
    print('DONE {"completion_tokens":2,"decode_seconds":1.0}', flush=True)
"""


class FakeTokenizer:
    def encode(self, text, add_special_tokens=True):
        return type("Encoding", (), {"ids": [1, 2]})()

    def decode(self, tokens, skip_special_tokens=True):
        return "hello" if tokens else ""


class DistributedHttpTest(unittest.TestCase):
    def setUp(self):
        with patch.object(cpu_server.Tokenizer, "from_file", return_value=FakeTokenizer()):
            self.worker = cpu_server.WorkerClient(
                None, None, "unused", None, None,
                command=[sys.executable, "-u", "-c", FAKE_COORDINATOR],
                generation_mode="npu",
            )
        self.server_ref = [None]
        self.server = cpu_server.ReusableThreadingHTTPServer(
            ("127.0.0.1", 0),
            cpu_server.make_handler(self.worker, self.server_ref, "test-key", "test-model"),
        )
        self.server_ref[0] = self.server
        self.thread = threading.Thread(target=self.server.serve_forever)
        self.thread.start()
        self.base = f"http://127.0.0.1:{self.server.server_port}"

    def tearDown(self):
        self.server.shutdown()
        self.thread.join()
        self.server.server_close()
        self.worker.shutdown()
        self.worker.proc.stdin.close()
        self.worker.proc.stdout.close()

    def request(self, path, payload=None, authenticated=True):
        headers = {"Authorization": "Bearer test-key"} if authenticated else {}
        data = None
        if payload is not None:
            headers["Content-Type"] = "application/json"
            data = json.dumps(payload).encode()
        with urlopen(Request(self.base + path, data=data, headers=headers), timeout=10) as response:
            return response.status, response.read().decode()

    def test_chat_usage_streaming_and_auth(self):
        with self.assertRaises(HTTPError) as error:
            self.request("/v1/models", authenticated=False)
        self.assertEqual(error.exception.code, 401)
        self.assertEqual(json.loads(self.request("/v1/models")[1])["data"][0]["id"], "test-model")
        payload = {"messages": [{"role": "user", "content": "hello"}], "max_tokens": 8}
        status, body = self.request("/v1/chat/completions", payload)
        result = json.loads(body)
        self.assertEqual(status, 200)
        self.assertEqual(result["choices"][0]["message"]["content"], "hello")
        self.assertEqual(result["usage"], {
            "prompt_tokens": 2, "completion_tokens": 2, "total_tokens": 4,
        })
        payload["stream"] = True
        status, body = self.request("/v1/chat/completions", payload)
        self.assertEqual(status, 200)
        self.assertIn('"content": "hello"', body)
        self.assertIn("data: [DONE]", body)


class SingleCpuProtocolTest(unittest.TestCase):
    def test_existing_worker_protocol_is_unchanged(self):
        source = FAKE_COORDINATOR.replace(
            '["GEN", "npu", "8", "1", "2"]', '["GEN", "8", "1", "2"]'
        ).replace(
            '"completion_tokens":2', '"prompt_tokens":2,"completion_tokens":2'
        )
        with patch.object(cpu_server.Tokenizer, "from_file", return_value=FakeTokenizer()):
            worker = cpu_server.WorkerClient(
                None, None, "unused", None, None,
                command=[sys.executable, "-u", "-c", source],
            )
        try:
            text, stats = worker.generate([1, 2], 8)
            self.assertEqual(text, "hello")
            self.assertEqual(stats["prompt_tokens"], 2)
        finally:
            worker.shutdown()
            worker.proc.stdin.close()
            worker.proc.stdout.close()


if __name__ == "__main__":
    unittest.main()
