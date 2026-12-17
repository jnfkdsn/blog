"""Small functional checks at scheduling, submission and delivery boundaries."""

import json
import unittest
from pathlib import Path

from engine.iteration import Engine, Request
from engine.scheduler import choose
from engine.teaching import Teaching, read, simulate
from observe import reconstruct, records

ROOT = Path(__file__).resolve().parents[1] / "results"


class Scheduling(unittest.TestCase):
    def test_one_page_changes_recovery_not_output(self):
        for pages, rows, end in ((5, 11, 15), (6, 10, 13)):
            sim = simulate(pages)
            self.assertEqual(
                sim["rounds"], json.loads((ROOT / f"{pages}pages.json").read_text())
            )
            self.assertEqual(
                (sim["summary"]["rows"], sim["summary"]["end"]), (rows, end)
            )
            self.assertTrue(sim["summary"]["serial_checked"])
        self.assertEqual(simulate(arrival=30)["rounds"][-2]["start"], 30)

    def test_wait_reserve_and_preempt(self):
        blocked = simulate(3, "wait")
        self.assertEqual(blocked["at"], 8)
        self.assertIsNone(blocked["decisions"][1]["order"])
        self.assertEqual(simulate(2)["status"], "rejected")
        for policy, cost in (("reserve", 10), ("evict", 12)):
            run = simulate(3, policy)
            self.assertEqual(run["summary"]["rows"], cost)
            self.assertEqual(len(run["scores"]), 1)

    def test_proposal_precedes_eviction(self):
        case = read("schedule.json")
        backend = Teaching(case, read("serial.json"), False)
        engine = Engine(backend, 4, 4, "evict")
        for name in ("A", "B"):
            req = case["requests"][name]
            engine.accept(Request(name, req["prompt"], req["limit"]))
        engine.turn()
        before = engine.view()
        self.assertTrue(all(r.peak is None for r in before))
        for bad in [[("A", 2)], [("B", 1)], [("A", 1), ("A", 1)]]:
            engine.planner = lambda *args: (["B"], bad)
            with self.assertRaises(ValueError):
                engine.turn()
            self.assertEqual(before, engine.view())

    def test_alternate_priority(self):
        def reversed_order(ready, *params):
            return choose(ready[::-1], *params)

        result = simulate(6, planner=reversed_order)
        self.assertEqual(result["rounds"][0]["rows"][0][0], "B")
        self.assertTrue(result["summary"]["serial_checked"])

    def test_corrupt_device_write_score_or_delivery(self):
        for key in ["slot", "score", "ordinal", "owner", "cancel"]:
            file = ROOT / ("release.json" if key == "cancel" else "rebuild.json")
            _, cases, t, m = next(records(file))
            reconstruct(cases, t, m)
            event = t["turns"][0]
            if key == "slot":
                event["evidence"]["launch"]["writes"][1][0] += 1
            elif key == "score":
                event["score"].pop()
            elif key == "ordinal":
                t["turns"][7]["delivered"][0][1] = 2
            elif key == "owner":
                event["tables"]["S"] = [0]
            else:
                event["exit"]["X#1"][1] = 0
            with self.assertRaises(ValueError, msg=key):
                reconstruct(cases, t, m)


if __name__ == "__main__":
    unittest.main()
