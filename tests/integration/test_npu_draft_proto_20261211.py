import json
import sys
import threading
import unittest
from io import StringIO
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "results"))
import cpu7b_npu_draft_proto_20261211 as proto
from cpu7b_native_draft_compare_worker_20261211 import NativeDraft
import qwen32b_npu_draft_server_20261211 as draft_server
from qwen32b_npu_draft_client_20261211 import DraftProxy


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


class DraftServerTests(unittest.TestCase):
    def test_requests_and_rollback(self):
        draft = FakeDraft()
        self.assertEqual(draft_server.request(draft, ["PREFILL", "1", "2"]),
                         {"token": None, "position": 2})
        self.assertEqual(draft_server.request(draft, ["DECODE", "4"]),
                         {"token": 5, "position": 3})
        self.assertEqual(draft_server.request(draft, ["POSITION", "2"]),
                         {"token": None, "position": 2})
        with self.assertRaisesRegex(ValueError, "rollback"):
            draft_server.request(draft, ["POSITION", "3"])
        for token in ("-1", "151936"):
            with self.subTest(token=token), self.assertRaisesRegex(ValueError, "token"):
                draft_server.request(draft, ["DECODE", token])
        self.assertEqual(draft_server.request(draft, ["RESET"]),
                         {"token": None, "position": 0})

    def test_remote_proxy_preserves_speculative_rollback(self):
        class FakeProbe:
            def __init__(self):
                self.draft = FakeDraft(step=2)

            def send(self, proc, text):
                self.command = text.split()

            def until(self, proc, prefix):
                return prefix + json.dumps(draft_server.request(self.draft, self.command))

        probe = FakeProbe()
        proxy = DraftProxy(probe, None)
        output, stats = proto.generate(FakeTarget(), proxy, [9], 8)
        self.assertEqual(output, list(range(10, 18)))
        self.assertGreater(stats["proposed"], 0)
        self.assertEqual(stats["accepted"], 0)
        self.assertEqual(proxy.position, probe.draft.position)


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

    def test_supported_widths_preserve_output_and_limit_batch_size(self):
        class CountingTarget(FakeTarget):
            def __init__(self):
                super().__init__()
                self.batch_sizes = []

            def batch(self, request, pos, tokens):
                self.batch_sizes.append(len(tokens))
                return super().batch(request, pos, tokens)

        for width in (1, 2, 3):
            for step in (1, 2):
                with self.subTest(width=width, step=step):
                    target = CountingTarget()
                    output, _ = proto.generate(target, FakeDraft(step=step), [9], 8,
                                               draft_width=width)
                    self.assertEqual(output, list(range(10, 18)))
                    self.assertEqual(max(target.batch_sizes), width + 1)

    def test_unsupported_width_is_rejected(self):
        for width in (0, 4):
            with self.subTest(width=width), self.assertRaisesRegex(ValueError, "draft width"):
                proto.generate(FakeTarget(), FakeDraft(), [9], 8, draft_width=width)

    def test_overlap_preserves_tokens_with_acceptance_rejection_and_stop(self):
        class PartialDraft(FakeDraft):
            def decode(self, token):
                self.position += 1
                return token + (2 if token == 11 else 1)

        for draft_factory, stop in ((FakeDraft, None), (lambda: FakeDraft(step=2), None),
                                    (PartialDraft, None),
                                    (lambda: FakeDraft(stop_at=12), 12)):
            expected, _ = proto.generate(FakeTarget(stop_at=stop), draft_factory(), [9], 12)
            actual, _ = proto.generate(FakeTarget(stop_at=stop), draft_factory(), [9], 12,
                                       overlap_last_draft=True)
            self.assertEqual(actual, expected)

    def test_overlap_starts_target_and_draft_before_either_finishes(self):
        target_started = threading.Event()
        draft_started = threading.Event()

        class Target(FakeTarget):
            def batch(self, request, pos, tokens):
                target_started.set()
                if not draft_started.wait(2):
                    raise TimeoutError("draft did not overlap target")
                return super().batch(request, pos, tokens)

        class Draft(FakeDraft):
            def __init__(self):
                super().__init__()
                self.calls = 0

            def decode(self, token):
                self.calls += 1
                if self.calls == 4:
                    draft_started.set()
                    if not target_started.wait(2):
                        raise TimeoutError("target did not overlap draft")
                return super().decode(token)

        output, _ = proto.generate(Target(), Draft(), [9], 6, overlap_last_draft=True)
        self.assertEqual(output, list(range(10, 16)))

    def test_overlap_reports_both_failures_after_waiting(self):
        class Target(FakeTarget):
            def batch(self, request, pos, tokens):
                raise RuntimeError("target failed")

        class Draft(FakeDraft):
            def __init__(self):
                super().__init__()
                self.calls = 0

            def decode(self, token):
                self.calls += 1
                if self.calls == 4:
                    raise ValueError("draft failed")
                return super().decode(token)

        with self.assertRaises(ExceptionGroup) as error:
            proto.generate(Target(), Draft(), [9], 6, overlap_last_draft=True)
        self.assertEqual({str(exc) for exc in error.exception.exceptions},
                         {"target failed", "draft failed"})

    def test_overlap_drains_draft_before_rejection_rollback(self):
        class Draft(FakeDraft):
            def __init__(self):
                self._position = 0
                self.cache = []
                self.calls = 0
                self.rollbacks = 0
                self.advance_finished = threading.Event()

            @property
            def position(self):
                return self._position

            @position.setter
            def position(self, pos):
                if 0 < pos < self._position:
                    if not self.advance_finished.is_set():
                        raise AssertionError("rollback raced the draft advance")
                    self.rollbacks += 1
                self.cache = self.cache[:pos]
                self._position = pos

            def prefill(self, tokens):
                self.cache.extend(tokens)
                self._position += len(tokens)

            def decode(self, token):
                self.calls += 1
                if len(self.cache) != self._position:
                    raise AssertionError("draft cache position mismatch")
                self.cache.append(token)
                self._position += 1
                if self.calls == 4:
                    self.advance_finished.set()
                return token + 2

        draft = Draft()
        output, _ = proto.generate(FakeTarget(), draft, [9], 8, overlap_last_draft=True)
        self.assertEqual(output, list(range(10, 18)))
        self.assertGreater(draft.rollbacks, 0)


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
