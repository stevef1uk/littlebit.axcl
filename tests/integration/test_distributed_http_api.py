#!/usr/bin/env python3
"""HTTP and coordinator-protocol coverage without hardware."""

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys
import threading
import time
import unittest
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.request import Request, urlopen

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "server"))
import cpu_server
import distributed_replicas_server
from replica_pool import ReplicaPool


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
            self.assertIsNotNone(stats["first_token_ms"])
        finally:
            worker.shutdown()
            worker.proc.stdin.close()
            worker.proc.stdout.close()


class FakeReplica:
    def __init__(self):
        self.meta = {"mode": "speculative", "max_context": 64, "vocab": 100, "layers": 28}
        self.tokenizer = FakeTokenizer()
        self.started = threading.Event()
        self.release = threading.Event()
        self.alive = True
        self.calls = []

    def is_alive(self):
        return self.alive

    def generate(self, token_ids, max_tokens, on_delta=None):
        self.calls.append(token_ids)
        self.started.set()
        if not self.release.wait(timeout=5):
            raise RuntimeError("test replica timed out")
        return "ok", {"completion_tokens": 1}

    def shutdown(self):
        self.alive = False


class ReplicaServerOptionsTest(unittest.TestCase):
    def test_prefill_option_defaults_to_16_and_can_be_overridden(self):
        argv = ["server", "--replica", "a,b", "--replica", "c,d",
                "--coordinator", "coordinator", "--draft-model-dir", "draft"]
        cases = (
            ([], ["--prefill-chunk", "16"]),
            (["--prefill-chunk", "0"], []),
            (["--prefill-chunk", "32"], ["--prefill-chunk", "32"]),
        )
        for extra, expected in cases:
            with self.subTest(extra=extra), \
                    patch.object(sys, "argv", argv + extra), \
                    patch.object(distributed_replicas_server, "WorkerClient",
                                 side_effect=lambda *a, **k: FakeReplica()) as create, \
                    patch.object(distributed_replicas_server, "serve"):
                distributed_replicas_server.main()
            commands = [call.kwargs["command"] for call in create.call_args_list]
            self.assertEqual(len(commands), 2)
            for command in commands:
                self.assertEqual("--prefill-chunk" in command, bool(expected))
                if expected:
                    self.assertEqual(command[-2:], expected)


class ReplicaPoolTest(unittest.TestCase):
    def test_least_loaded_queue_limit_and_shutdown(self):
        workers = [FakeReplica(), FakeReplica()]
        pool = ReplicaPool(workers, max_pending=3)
        try:
            with ThreadPoolExecutor(max_workers=3) as executor:
                first = executor.submit(pool.generate, [1], 1)
                self.assertTrue(workers[0].started.wait(timeout=5))
                second = executor.submit(pool.generate, [2], 1)
                self.assertTrue(workers[1].started.wait(timeout=5))
                third = executor.submit(pool.generate, [3], 1)
                deadline = time.monotonic() + 5
                while sum(pool.pending) != 3 and time.monotonic() < deadline:
                    time.sleep(0.01)
                self.assertEqual(pool.pending, [2, 1])
                with self.assertRaisesRegex(ValueError, "queue is full"):
                    pool.generate([4], 1)
                workers[0].release.set()
                workers[1].release.set()
                results = [future.result(timeout=5) for future in (first, second, third)]
            self.assertEqual([stats["replica"] for _, stats in results], [0, 1, 0])
            self.assertEqual(workers[0].calls, [[1], [3]])
            self.assertTrue(all(stats["queue_wait_ms"] >= 0 for _, stats in results))
        finally:
            for worker in workers:
                worker.release.set()
            pool.shutdown()
        self.assertFalse(pool.is_alive())
        with self.assertRaisesRegex(RuntimeError, "shutting down"):
            pool.generate([1], 1)

    def test_unavailable_replica_is_not_assigned(self):
        workers = [FakeReplica(), FakeReplica()]
        workers[0].alive = False
        workers[1].release.set()
        pool = ReplicaPool(workers)
        try:
            self.assertFalse(pool.is_alive())
            _, stats = pool.generate([7], 1)
            self.assertEqual(stats["replica"], 1)
            workers[1].alive = False
            with self.assertRaisesRegex(RuntimeError, "no replica"):
                pool.generate([8], 1)
        finally:
            pool.shutdown()

    def test_failed_live_coordinator_is_quarantined(self):
        class BrokenReplica(FakeReplica):
            def generate(self, token_ids, max_tokens, on_delta=None):
                self.calls.append(token_ids)
                raise RuntimeError("cluster reset failed")

        workers = [BrokenReplica(), FakeReplica()]
        workers[1].release.set()
        pool = ReplicaPool(workers)
        try:
            with self.assertRaisesRegex(RuntimeError, "cluster reset failed"):
                pool.generate([1], 1)
            self.assertTrue(workers[0].is_alive())
            self.assertFalse(pool.is_alive())
            _, stats = pool.generate([2], 1)
            self.assertEqual(stats["replica"], 1)
            _, stats = pool.generate([3], 1)
            self.assertEqual(stats["replica"], 1)
            self.assertEqual(workers[0].calls, [[1]])
        finally:
            pool.shutdown()

    def test_partial_stream_is_not_replayed_after_worker_loss(self):
        class BrokenReplica(FakeReplica):
            def generate(self, token_ids, max_tokens, on_delta=None):
                self.calls.append(token_ids)
                on_delta("partial")
                raise RuntimeError("worker lost during inference")

        workers = [BrokenReplica(), FakeReplica()]
        workers[1].release.set()
        pool = ReplicaPool(workers)
        chunks = []
        try:
            with self.assertRaisesRegex(RuntimeError, "worker lost"):
                pool.generate([1], 1, chunks.append)
            self.assertEqual(chunks, ["partial"])
            self.assertEqual(workers[1].calls, [])
            self.assertFalse(pool.is_alive())
        finally:
            pool.shutdown()

    def test_live_coordinator_error_quarantines_partial_stream(self):
        source = r"""
import sys
print('READY {"mode":"speculative","max_context":64,"vocab":100,"layers":28}', flush=True)
for line in sys.stdin:
    if line.strip() == "QUIT":
        print("BYE", flush=True)
        break
    print("CHUNK 3", flush=True)
    print("ERROR worker lost during inference", flush=True)
"""
        with patch.object(cpu_server.Tokenizer, "from_file", return_value=FakeTokenizer()):
            broken = cpu_server.WorkerClient(
                None, None, "unused", None, None,
                command=[sys.executable, "-u", "-c", source])
        healthy = FakeReplica()
        healthy.release.set()
        pool = ReplicaPool([broken, healthy])
        chunks = []
        try:
            with self.assertRaisesRegex(RuntimeError, "worker lost"):
                pool.generate([1, 2], 8, chunks.append)
            self.assertEqual(chunks, ["hello"])
            self.assertTrue(broken.is_alive())
            self.assertFalse(pool.is_alive())
            _, stats = pool.generate([3], 1)
            self.assertEqual(stats["replica"], 1)
        finally:
            pool.shutdown()
            broken.proc.stdin.close()
            broken.proc.stdout.close()

    def test_http_health_degrades_after_request_failure(self):
        class BrokenReplica(FakeReplica):
            def generate(self, token_ids, max_tokens, on_delta=None):
                raise RuntimeError("cluster reset failed")

        class WorkingReplica(FakeReplica):
            def generate(self, token_ids, max_tokens, on_delta=None):
                return "ok", {"prompt_tokens": len(token_ids), "completion_tokens": 1}

        pool = ReplicaPool([BrokenReplica(), WorkingReplica()])
        server_ref = [None]
        server = cpu_server.ReusableThreadingHTTPServer(
            ("127.0.0.1", 0), cpu_server.make_handler(pool, server_ref, "", "test-model"))
        server_ref[0] = server
        thread = threading.Thread(target=server.serve_forever)
        thread.start()
        base = f"http://127.0.0.1:{server.server_port}"
        payload = json.dumps({"prompt": "hello", "max_tokens": 1}).encode()
        try:
            with urlopen(base + "/health", timeout=5) as response:
                self.assertEqual(response.status, 200)
            with self.assertRaises(HTTPError) as failed:
                urlopen(Request(base + "/v1/chat/completions", data=payload), timeout=5)
            self.assertEqual(failed.exception.code, 500)
            with self.assertRaises(HTTPError) as health:
                urlopen(base + "/health", timeout=5)
            self.assertEqual(health.exception.code, 503)
            with urlopen(Request(base + "/v1/chat/completions", data=payload), timeout=5) as response:
                result = json.load(response)
            self.assertEqual(result["choices"][0]["message"]["content"], "ok")
            self.assertEqual(result["performance"]["replica"], 1)
        finally:
            server.shutdown()
            thread.join()
            server.server_close()
            pool.shutdown()

    def test_queued_work_does_not_use_failed_replica(self):
        class BrokenReplica(FakeReplica):
            def generate(self, token_ids, max_tokens, on_delta=None):
                self.calls.append(token_ids)
                self.started.set()
                if not self.release.wait(timeout=5):
                    raise RuntimeError("test replica timed out")
                raise RuntimeError("worker lost during inference")

        workers = [BrokenReplica(), FakeReplica()]
        pool = ReplicaPool(workers, max_pending=3)
        try:
            with ThreadPoolExecutor(max_workers=3) as executor:
                first = executor.submit(pool.generate, [1], 1)
                self.assertTrue(workers[0].started.wait(timeout=5))
                second = executor.submit(pool.generate, [2], 1)
                self.assertTrue(workers[1].started.wait(timeout=5))
                third = executor.submit(pool.generate, [3], 1)
                deadline = time.monotonic() + 5
                while sum(pool.pending) != 3 and time.monotonic() < deadline:
                    time.sleep(0.01)
                self.assertEqual(pool.pending, [2, 1])
                workers[0].release.set()
                with self.assertRaisesRegex(RuntimeError, "worker lost"):
                    first.result(timeout=5)
                with self.assertRaisesRegex(RuntimeError, "unavailable"):
                    third.result(timeout=5)
                workers[1].release.set()
                self.assertEqual(second.result(timeout=5)[1]["replica"], 1)
                self.assertEqual(workers[0].calls, [[1]])
        finally:
            for worker in workers:
                worker.release.set()
            pool.shutdown()


if __name__ == "__main__":
    unittest.main()
