"""Run from examples/inference-systems. No external weights or network."""

import unittest
from copy import deepcopy
from itertools import permutations

import torch

from checks.contract import checked
from checks.events import inspect
from checks.numeric import error
from engine import mini, service
from engine.rows import plan_rows, selected
from run import read


class OutputTests(unittest.TestCase):
    def test_position_not_token(self):
        segments = {
            "A": dict(past=5, input=[4, 4], score=[6, 7], next=True),
            "B": dict(past=0, input=[4], score=[], next=False),
            "C": dict(past=7, input=[4], score=[8], next=False),
        }
        for order in permutations(segments):
            p = checked(plan_rows, dict(order=order, requests=segments))
            self.assertEqual(len(selected(p)), 3)
            self.assertEqual(p["rows"][p["next"]["A"]], ["A", 6, 4])
        self.assertEqual(selected(plan_rows(["B"], {"B": segments["B"]})), [])

    def test_missing_source(self):
        for past, t in ((0, 0), (1, 1), (1, 3)):
            with self.assertRaises(ValueError):
                plan_rows(["B"], {"B": dict(past=past, input=[2], score=[t], next=True)})

    def test_mixed(self):
        for key, fixture in read("results/mixed.json").items():
            order, requirement = key.split("-")
            case = read("cases/three.json")
            case["order"] = list(order)
            b = case["requests"]["B"]
            b.update(
                score=[] if requirement == "next" else [1],
                next=requirement in ("next", "both"),
                input=[4] if requirement == "short" else [4, 2],
            )
            trace = mini.compare(case, plan_rows)
            self.assertEqual(trace["next_ids"], fixture["next_ids"])
            self.assertEqual(trace["plan"], fixture["plan"])
            self.assertEqual(trace["layout"]["mask"], fixture["layout"]["mask"])
            if b["score"]:
                self.assertAlmostEqual(trace["score"], -3.719226, places=5)
                self.assertAlmostEqual(trace["leak_score"], -3.667267, places=5)

    def test_nan_and_infinity(self):
        for value in (float("nan"), float("inf"), -float("inf")):
            with self.assertRaises(ValueError):
                error(torch.tensor([value]), torch.tensor([value]), "fault")

    def test_streams(self):
        case = read("cases/streams.json")
        for mode in ("single", "merge", "cancel"):
            log = service.run(case, plan_rows, mode)
            self.assertEqual(inspect(case, log), read(f"results/{mode}.json")["summary"])
            self.assertEqual(log["turns"], read(f"results/{mode}.json")["turns"])
        self.assertEqual(log["turns"][-1]["plan"]["next"], {"C": 0})

    def test_mutations(self):
        case = read("cases/streams.json")
        log = read("results/cancel.json")
        for kind in ("send", "receive", "release", "cancel", "discard", "commit"):
            wrong = deepcopy(log)
            idx = next(i for i, e in enumerate(wrong["events"]) if e[2] == kind)
            del wrong["events"][idx]
            with self.assertRaises(ValueError, msg=kind):
                inspect(case, wrong)
        late = deepcopy(log)
        late["turns"][-1] = read("results/merge.json")["turns"][-1]
        with self.assertRaises(ValueError):
            inspect(case, late)


if __name__ == "__main__":
    unittest.main()
