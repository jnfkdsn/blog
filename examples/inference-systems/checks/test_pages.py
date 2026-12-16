"""Logic, not latency. No dependency on a particular GPU or library version."""

import math
from itertools import permutations
import unittest

from engine.pages import Pool, Table, descriptor, reuse
from engine.reduction import merge, partial, result
from pages import replace, restore


class PageTest(unittest.TestCase):
    def test_table_order_and_full_tail(self):
        for order in permutations(range(4)):
            b, c = Table(5, order[:3]), Table(2, order[3:])
            self.assertEqual(b.locate(3, 2), (order[1], 1))
            with self.assertRaises(IndexError):
                b.locate(5, 2)
            self.assertEqual(
                descriptor([b, c], [3, 2], 2),
                ([0, 3, 5], [0, 3, 4], list(order), [1, 2]),
            )

    def test_fork_and_last_reader(self):
        for order in ("LR", "RL"):
            p = Pool(3, 2)
            p.open("x")
            p.finish("x", p.reserve("x", 3, None))
            for k in order:
                p.fork("x", k)
            p.drop("x")
            copies = []
            for k in order:
                p.finish(k, p.reserve(k, 1, lambda *args: copies.append(args)))
            self.assertEqual(copies, [(1, 2, 1)])
            ticket, held = p.pin(order[0])
            for k in order:
                p.drop(k)
            self.assertEqual(held.pages, (0, 2))
            self.assertEqual(p.free(), [1])
            p.complete(ticket)
            self.assertEqual(p.free(), [0, 1, 2])

    def test_reserve_reject_and_late_completion(self):
        p = Pool(2, 2)
        p.open("A")
        p.finish("A", p.reserve("A", 1, None))
        p.fork("A", "B")
        with self.assertRaises(MemoryError):
            p.reserve("B", 2, None)
        self.assertEqual(p.refs, [2, 0])
        draft = p.reserve("B", 1, lambda *args: None)
        self.assertFalse(p.free())
        with self.assertRaises(RuntimeError):
            p.drop("B")
        p.finish("B", draft, abort=True)
        new = p.reserve("B", 1, lambda *args: None)
        with self.assertRaises(ValueError):
            p.finish("B", draft)
        p.finish("B", new)
        self.assertEqual(p.refs, [1, 1])

    def test_reuse_requires_input_rows(self):
        a = list(range(129))
        self.assertEqual(reuse(a, a[:-1], 16), (128, 8, 112))
        self.assertEqual(reuse(a, a, 16)[2], 128)
        self.assertEqual(reuse(a, a, 16, first_row=63)[2], 48)
        self.assertEqual(reuse(a, a, 16, same_identity=False)[2], 0)
        b = a.copy()
        b[2] = 999
        self.assertEqual(reuse(a, b, 16)[1], 0)

    def test_mass_not_page_mean(self):
        s = [1000, 1000, 1001]
        v = [1, 3, 8]
        for order in permutations(range(3)):
            state = None
            for i in order:
                state = merge(state, partial([s[i]], [[v[i]]]))
            self.assertAlmostEqual(result(state)[0], (4 + 8 * math.e) / (2 + math.e))
        with self.assertRaises(ValueError):
            result(merge(None, None))

    def test_policy_is_not_hit_count(self):
        a = replace("ABABCDABAB", "lfu")
        b = replace("ABABCDABAB", "cost")
        self.assertEqual(a[0].count("-"), b[0].count("-"))
        self.assertGreater(a[1], b[1])
        self.assertEqual([restore(x)["wait"] for x in (0, 6, 12)], [8, 2, 0])
