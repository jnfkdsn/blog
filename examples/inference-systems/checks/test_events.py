"""Run from examples/inference-systems with python3 -m unittest checks.test_events."""

from copy import deepcopy
import unittest

from checks.events import inspect
from run import read


class TraceTests(unittest.TestCase):
    def setUp(self):
        self.case = read("cases/streams.json")
        self.log = read("results/single.json")

    def rejected(self, log, reason):
        # Even a stale summary is no help. The verifier has to read the trace.
        self.assertEqual(log["summary"], self.log["summary"])
        with self.assertRaisesRegex(ValueError, reason):
            inspect(self.case, log)

    def test_valid_modes(self):
        for mode in ("single", "merge", "cancel"):
            log = read(f"results/{mode}.json")
            expected = log.pop("summary")
            self.assertEqual(inspect(self.case, log), expected)

    def test_cross_request_sources(self):
        log = deepcopy(self.log)
        log["turns"][1]["plan"]["next"]["A"] = 2
        self.rejected(log, "continuation")
        log = deepcopy(self.log)
        log["turns"][1]["plan"]["score"][0][2] = 0
        self.rejected(log, "target")

    def test_inputs_and_position(self):
        for column, wrong in ((1, 13), (2, 14)):
            log = deepcopy(self.log)
            log["turns"][1]["plan"]["rows"][0][column] = wrong
            self.rejected(log, "row 0")
        log = deepcopy(self.log)
        log["turns"][1]["plan"]["rows"].pop()
        self.rejected(log, "number of input rows")

    def test_event_times(self):
        for name, kind, time, reason in (
            ("A", "commit", 4, "turn completion"),
            ("B", "commit", 2, "before arrival"),
            ("B", "score", 8, "prompt scores"),
            ("B", "commit", 10, "turn completion"),
        ):
            with self.subTest(name=name, kind=kind, time=time):
                log = deepcopy(self.log)
                next(e for e in log["events"] if e[1:3] == [name, kind])[0] = time
                log["events"].sort(key=lambda e: e[0])
                self.rejected(log, reason)
        self.case["requests"]["B"]["arrival"] = 6
        self.rejected(self.log, "scheduled before arrival")

    def test_score_domain(self):
        for wrong in (1.0, float("nan"), float("inf"), float("-inf"), False):
            log = deepcopy(self.log)
            next(e for e in log["events"] if e[2] == "score")[-1] = wrong
            self.rejected(log, "log probability")

    def test_changed_policy_and_duplicate_commit(self):
        log = deepcopy(self.log)
        log["mode"] = "merge"
        self.rejected(log, "wrong send")
        log = deepcopy(self.log)
        log["events"].insert(0, log["events"][0].copy())
        self.rejected(log, "duplicate")

    def test_delivery_fields_are_integers(self):
        for kind in ("send", "receive"):
            for first, tokens in [(True, [13]), (1, [13.0])]:
                log = deepcopy(self.log)
                event = next(e for e in log["events"] if e[1:3] == ["A", kind])
                event[3:] = [first, tokens]
                self.rejected(log, "integer sequence number")

    def test_delivery_after_release_is_legal(self):
        out = inspect(self.case, self.log)
        self.assertLess(out["B"]["release"], out["B"]["times"][0])
        log = deepcopy(self.log)
        next(e for e in log["events"] if e[1:3] == ["B", "release"])[0] = 10
        log["events"].sort(key=lambda e: e[0])
        self.rejected(log, "last use")
