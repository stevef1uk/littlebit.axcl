import sys
import threading
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "results"))
import cpu7b_npu_draft_proto_20261211 as proto
import cpu7b_parallel_prefill_20261211 as parallel
from test_npu_draft_proto_20261211 import FakeDraft, FakeTarget


class QueuedTarget(FakeTarget):
    max_pos = 256

    def __init__(self):
        super().__init__()
        self.pending = {}
        self.peak = 0

    def reset(self):
        super().reset()
        self.pending.clear()
        self.peak = 0

    def forward(self, request, pos, tokens):
        assert pos == self.position
        self.position += len(tokens)
        self.pending[request] = (pos + len(tokens) - 1, self.predict(tokens[-1]))
        self.peak = max(self.peak, len(self.pending))

    def result(self, request, pos):
        expected_pos, token = self.pending.pop(request)
        assert pos == expected_pos
        return token


class ParallelPrefillTests(unittest.TestCase):
    def test_pipeline_and_concurrent_match_sequential_with_rollback(self):
        for size in (1, 32, 33, 65, 129):
            for step in (1, 2):
                prompt = list(range(1, size + 1))
                expected, _ = proto.generate(QueuedTarget(), FakeDraft(step=step), prompt, 8)
                for pipelined, concurrent in ((True, False), (False, True), (True, True)):
                    target = QueuedTarget()

                    def selected(cluster, draft, tokens):
                        return parallel.prefill(cluster, draft, tokens,
                                                pipelined=pipelined, concurrent=concurrent)

                    actual, stats = proto.generate(target, FakeDraft(step=step), prompt, 8,
                                                   prefill_fn=selected)
                    self.assertEqual(actual, expected)
                    self.assertEqual(target.peak, 2 if pipelined and size > 32 else 1)
                    self.assertGreaterEqual(stats["prefill_wall_seconds"], 0)
                    if step == 2:
                        self.assertEqual(stats["accepted"], 0)

    def test_target_and_draft_actually_overlap(self):
        target_started = threading.Event()
        draft_started = threading.Event()

        class Target(QueuedTarget):
            def forward(self, request, pos, tokens):
                target_started.set()
                if not draft_started.wait(2):
                    raise TimeoutError("draft did not start concurrently")
                super().forward(request, pos, tokens)

        class Draft(FakeDraft):
            def prefill(self, tokens):
                draft_started.set()
                if not target_started.wait(2):
                    raise TimeoutError("target did not start concurrently")
                super().prefill(tokens)

        token, request, _, _ = parallel.prefill(
            Target(), Draft(), [1, 2], pipelined=True, concurrent=True
        )
        self.assertEqual((token, request), (3, 1))

    def test_both_concurrent_failures_are_reported(self):
        class Target(QueuedTarget):
            def forward(self, request, pos, tokens):
                raise RuntimeError("target failed")

        class Draft(FakeDraft):
            def prefill(self, tokens):
                raise ValueError("draft failed")

        with self.assertRaises(ExceptionGroup) as error:
            parallel.prefill(Target(), Draft(), [1], pipelined=True, concurrent=True)
        self.assertEqual({str(exc) for exc in error.exception.exceptions},
                         {"target failed", "draft failed"})


if __name__ == "__main__":
    unittest.main()
