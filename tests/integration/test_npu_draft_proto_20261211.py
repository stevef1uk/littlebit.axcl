import sys
import unittest
from io import StringIO
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "results"))
import cpu7b_npu_draft_proto_20261211 as proto
from cpu7b_native_draft_compare_worker_20261211 import NativeDraft


class FakeTarget:
    vocab = 151936
    max_pos = 64

    def __init__(self, stop_at=None):
        self.stop_at = stop_at
        self.position = 0
        self.last = None

    def predict(self, token):
        return 151645 if token == self.stop_at else token + 1

    def reset(self):
        self.position = 0

    def forward(self, request, pos, tokens):
        assert pos == self.position
        self.position += len(tokens)
        self.last = self.predict(tokens[-1])

    def result(self, request, pos):
        assert pos == self.position - 1
        return self.last

    def batch(self, request, pos, tokens):
        assert pos == self.position
        self.position += len(tokens)
        return [self.predict(token) for token in tokens]

    def rollback(self, request, pos):
        self.position = pos


class FakeDraft:
    def __init__(self, step=1, stop_at=None):
        self.step = step
        self.stop_at = stop_at
        self.position = 0

    def reset(self):
        self.position = 0

    def prefill(self, tokens):
        self.position += len(tokens)

    def decode(self, token):
        self.position += 1
        return 151645 if token == self.stop_at else token + self.step

    def select_token(self, logits):
        return logits


class SpeculativeTests(unittest.TestCase):
    def test_full_acceptance(self):
        output, stats = proto.generate(FakeTarget(), FakeDraft(), [9], 8)
        self.assertEqual(output, list(range(10, 18)))
        self.assertGreater(stats["accepted"], 0)
        self.assertEqual(stats["accepted"], stats["proposed"])

    def test_rejection_rolls_back_both_caches(self):
        output, stats = proto.generate(FakeTarget(), FakeDraft(step=2), [9], 8)
        self.assertEqual(output, list(range(10, 18)))
        self.assertGreater(stats["proposed"], 0)
        self.assertEqual(stats["accepted"], 0)

    def test_partial_acceptance_and_rejection(self):
        class PartialDraft(FakeDraft):
            def decode(self, token):
                self.position += 1
                return token + (2 if token == 11 else 1)

        output, stats = proto.generate(FakeTarget(), PartialDraft(), [9], 8)
        self.assertEqual(output, list(range(10, 18)))
        self.assertGreater(stats["accepted"], 0)
        self.assertLess(stats["accepted"], stats["proposed"])

    def test_accepted_stop_is_not_emitted(self):
        output, _ = proto.generate(FakeTarget(stop_at=12),
                                   FakeDraft(stop_at=12), [9], 8)
        self.assertEqual(output, [10, 11, 12])


class NativeDraftProtocolTests(unittest.TestCase):
    def test_prefill_decode_and_rollback_positions(self):
        draft = NativeDraft.__new__(NativeDraft)
        draft._position = 0
        draft.proc = SimpleNamespace(
            stdin=StringIO(),
            stdout=StringIO("TOKEN 10 2\nTOKEN 11 3\nOK 2\nTOKEN 11 3\n"),
            poll=lambda: None,
        )
        self.assertEqual(draft.prefill([8, 9]), 10)
        self.assertEqual(draft.decode(10), 11)
        draft.position = 2
        self.assertEqual(draft.decode(10), 11)
        self.assertEqual(draft.position, 3)
        self.assertEqual(
            draft.proc.stdin.getvalue(),
            "PREFILL 8 9\nDECODE 10\nROLLBACK 2\nDECODE 10\n",
        )

    def test_wrong_native_position_fails(self):
        draft = NativeDraft.__new__(NativeDraft)
        draft._position = 0
        draft.proc = SimpleNamespace(
            stdin=StringIO(), stdout=StringIO("TOKEN 10 3\n"), poll=lambda: None
        )
        with self.assertRaisesRegex(RuntimeError, "prefill position mismatch"):
            draft.prefill([8, 9])


if __name__ == "__main__":
    unittest.main()
