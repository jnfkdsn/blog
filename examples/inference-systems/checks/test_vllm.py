"""Regression tests against the recorded, synchronous Qwen run. No engine required."""

import json
import unittest
from pathlib import Path

from comparisons.read import read


class EngineTraceTests(unittest.TestCase):
    def setUp(self):
        path = Path(__file__).resolve().parents[1] / "results/vllm.json"
        self.events = json.loads(path.read_text())

    def index(self, kind, name=None):
        return next(
            i for i, e in enumerate(self.events) if e["event"] == kind and e.get("name") == name
        )

    def move(self, src, dst):
        # Preserve monotonically increasing times to test the order of events itself.
        times = [e["at_ns"] for e in self.events]
        self.events.insert(dst, self.events.pop(src))
        for t, e in zip(times, self.events):
            e["at_ns"] = t

    def test_record(self):
        self.assertEqual(len(read(self.events)), 18)

    def test_release_before_cancel(self):
        self.move(self.index("free", "cancel"), self.index("cancel"))
        with self.assertRaisesRegex(ValueError, "before cancellation"):
            read(self.events)

    def test_release_in_wrong_round(self):
        self.move(self.index("free", "A"), self.index("output", "A"))
        with self.assertRaisesRegex(ValueError, "premature release"):
            read(self.events)

    def test_invalid_prompt_scores(self):
        first = self.events[self.index("output", "score")]
        for value in (None, 0.1, float("nan"), float("-inf"), False):
            first["prompt_scores"] = [None] + [value] * 3
            with self.assertRaisesRegex(ValueError, "invalid prompt scores"):
                read(self.events)

    def test_return_has_pending_work(self):
        self.events[self.index("return")]["pending"] = True
        with self.assertRaisesRegex(ValueError, "incomplete abort"):
            read(self.events)

    def test_changed_score_in_later_snapshot(self):
        second = [e for e in self.events if e["event"] == "output" and e["name"] == "A"][1]
        second["scores"][0] -= 0.1
        with self.assertRaisesRegex(ValueError, "changed cumulative"):
            read(self.events)

    def test_missing_output(self):
        del self.events[self.index("output", "B")]
        with self.assertRaisesRegex(ValueError, "unfinished synchronous step"):
            read(self.events)
