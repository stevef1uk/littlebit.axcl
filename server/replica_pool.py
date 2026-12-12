"""Bounded least-loaded queue for independent single-request workers."""

from concurrent.futures import ThreadPoolExecutor
import threading
import time


class ReplicaPool:
    def __init__(self, workers, max_pending=32):
        if not workers or max_pending < len(workers):
            raise ValueError("replicas and sufficient queue capacity are required")
        self.workers = list(workers)
        self.tokenizer = workers[0].tokenizer
        self.meta = dict(workers[0].meta)
        for worker in workers[1:]:
            for key in ("mode", "max_context", "vocab", "layers"):
                if worker.meta.get(key) != self.meta.get(key):
                    raise ValueError(f"replica metadata mismatch: {key}")
        self.meta["replicas"] = len(workers)
        self.lock = threading.Lock()
        self.pending = [0] * len(workers)
        self.failed = [False] * len(workers)
        self.max_pending = max_pending
        self.next_replica = 0
        self.closed = False
        self.executors = [ThreadPoolExecutor(max_workers=1) for _ in workers]

    def is_alive(self):
        with self.lock:
            return not self.closed and all(
                not self.failed[i] and worker.is_alive()
                for i, worker in enumerate(self.workers)
            )

    def generate(self, token_ids, max_tokens, on_delta=None):
        submitted = time.monotonic()
        with self.lock:
            if self.closed:
                raise RuntimeError("replica pool is shutting down")
            if sum(self.pending) >= self.max_pending:
                raise ValueError("replica queue is full")
            available = [
                i for i, worker in enumerate(self.workers)
                if not self.failed[i] and worker.is_alive()
            ]
            if not available:
                raise RuntimeError("no replica is available")
            index = min(available, key=lambda i: (
                self.pending[i], (i - self.next_replica) % len(self.workers)))
            self.next_replica = (index + 1) % len(self.workers)
            self.pending[index] += 1

            def execute():
                queue_wait_ms = (time.monotonic() - submitted) * 1000.0
                try:
                    with self.lock:
                        if self.failed[index] or not self.workers[index].is_alive():
                            self.failed[index] = True
                            raise RuntimeError(f"replica {index} is unavailable")
                    try:
                        text, stats = self.workers[index].generate(token_ids, max_tokens, on_delta)
                    except Exception:
                        with self.lock:
                            self.failed[index] = True
                        raise
                    stats["replica"] = index
                    stats["queue_wait_ms"] = queue_wait_ms
                    return text, stats
                finally:
                    with self.lock:
                        self.pending[index] -= 1

            try:
                future = self.executors[index].submit(execute)
            except RuntimeError:
                self.pending[index] -= 1
                raise
        return future.result()

    def shutdown(self):
        with self.lock:
            if self.closed:
                return
            self.closed = True
        for executor in self.executors:
            executor.shutdown(wait=True)
        for worker in self.workers:
            worker.shutdown()
