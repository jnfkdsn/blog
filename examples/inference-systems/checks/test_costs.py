"""Cross-check useful pairs, outputs, byte counts and growth using independent references."""

from itertools import product
import unittest

from engine.rows import layout, plan_rows, selected
from run import read
from costs import MODELS, count, from_record


class WorkTest(unittest.TestCase):
    def test_trace(self):
        parts, m = from_record()
        self.assertEqual((parts, m), ([(4, 1), (0, 5)], 2))
        work = count(MODELS["q25"], parts, m)
        self.assertEqual(work["pairs"], 20)
        self.assertEqual(
            sum(v for k, v in work.items() if k.endswith("_flops")), 4840177664
        )
        self.assertEqual(work["kv_write"], 6 * 12288)

    def test_score_does_not_change_history(self):
        s = read("cases/three.json")
        plan = plan_rows(**s)
        s["requests"]["B"]["score"] = []
        other = plan_rows(**s)
        parts = [(3, 1), (0, 2)]
        a, b = [count(MODELS["mini"], parts, len(selected(p))) for p in (plan, other)]
        self.assertEqual((a["pairs"], a["flat_rectangle"]), (7, 18))
        self.assertEqual(a["head_flops"] - b["head_flops"], 1024)
        self.assertEqual(a["live_kv"], b["live_kv"])

    def test_mask_and_page_ids(self):
        for h, k, q, r in product(range(4), range(4), range(1, 4), range(1, 4)):
            segments = [(h, q), (k, r)]
            plan = plan_rows(
                ["A", "B"],
                {
                    n: dict(past=i, input=[4] * j, score=[], next=True)
                    for n, (i, j) in zip("AB", segments)
                },
            )
            grid = layout(plan)
            for size in (1, 2, 3, 4):
                work = count(MODELS["mini"], segments, 2, size)
                self.assertEqual(work["pairs"], sum(map(sum, grid["mask"])))
                self.assertEqual(
                    work["pages_after"], len({(n, p // size) for n, p in grid["keys"]})
                )

    def test_growth_and_distribution(self):
        shape = MODELS["q3"]
        before = count(shape, [(4096, 1)] * 4, 4)
        self.assertEqual(before["pages_after"] - before["pages_before"], 4)
        self.assertEqual(before["page_bytes"] * 4, 7 * 1024**2)
        a, b = [count(shape, parts, 2) for parts in ([(1, 1), (9, 1)], [(5, 1)] * 2)]
        self.assertEqual(a["pairs"], b["pairs"])
        self.assertNotEqual(a["padded_rectangle"], b["padded_rectangle"])
