import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "results"))
import cpu7b_two_replica_overlap_coord_20261213 as coordinator
from test_npu_draft_proto_20261211 import FakeDraft
from test_parallel_prefill_20261211 import QueuedTarget


class FirstTokenTests(unittest.TestCase):
    def test_first_token_arrives_before_decode_for_both_modes(self):
        for concurrent in (False, True):
            with self.subTest(concurrent=concurrent):
                events = []

                class Target(QueuedTarget):
                    def batch(self, *args):
                        self_test.assertEqual(len(events), 1)
                        return super().batch(*args)

                self_test = self
                stats = coordinator.generate_with_first_token(
                    Target(), FakeDraft(), [1, 2, 3], 8, concurrent,
                    lambda tokens: events.append(list(tokens)),
                )
                self.assertEqual(len(events[0]), 1)
                self.assertEqual(sum(map(len, events)), 8)
                self.assertEqual(stats["completion_tokens"], 8)

    def test_stop_token_is_not_emitted(self):
        class Target(QueuedTarget):
            def result(self, request, position):
                super().result(request, position)
                return next(iter(coordinator.STOP_TOKENS))

        events = []
        stats = coordinator.generate_with_first_token(
            Target(), FakeDraft(), [1, 2], 8, False, events.append
        )
        self.assertEqual(events, [])
        self.assertEqual(stats["completion_tokens"], 0)


if __name__ == "__main__":
    unittest.main()
