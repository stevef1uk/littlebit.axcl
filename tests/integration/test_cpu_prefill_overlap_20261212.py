import sys
import threading
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "results"))
import cpu7b_cpu_prefill_overlap_20261212 as overlap
import cpu7b_npu_draft_proto_20261211 as proto
from test_npu_draft_proto_20261211 import FakeDraft
from test_parallel_prefill_20261211 import QueuedTarget


class CpuPrefillOverlapTests(unittest.TestCase):
    def test_overlap_preserves_tokens_across_chunk_boundaries_and_rejections(self):
        for size in (1, 15, 16, 17, 33):
            for step in (1, 2):
                with self.subTest(size=size, step=step):
                    prompt = list(range(1, size + 1))
                    serial, _ = proto.generate(
                        QueuedTarget(), FakeDraft(step=step), prompt, 8,
                        prefill_fn=lambda c, d, p: overlap.prefill(c, d, p, concurrent=False),
                    )
                    target = QueuedTarget()
                    concurrent, stats = proto.generate(
                        target, FakeDraft(step=step), prompt, 8,
                        prefill_fn=lambda c, d, p: overlap.prefill(c, d, p, concurrent=True),
                    )
                    self.assertEqual(concurrent, serial)
                    self.assertEqual(target.peak, 2 if size > 16 else 1)
                    if step == 2:
                        self.assertEqual(stats["accepted"], 0)

    def test_target_and_draft_start_concurrently(self):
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

        token, request, _, _ = overlap.prefill(Target(), Draft(), [1, 2], concurrent=True)
        self.assertEqual((token, request), (3, 1))

    def test_concurrent_failures_are_both_reported(self):
        class Target(QueuedTarget):
            def forward(self, request, pos, tokens):
                raise RuntimeError("target failed")

        class Draft(FakeDraft):
            def prefill(self, tokens):
                raise ValueError("draft failed")

        with self.assertRaises(ExceptionGroup) as error:
            overlap.prefill(Target(), Draft(), [1], concurrent=True)
        self.assertEqual({str(exc) for exc in error.exception.exceptions},
                         {"target failed", "draft failed"})


if __name__ == "__main__":
    unittest.main()
