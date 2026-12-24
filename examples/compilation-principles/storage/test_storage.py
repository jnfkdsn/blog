from itertools import permutations, product
from unittest import TestCase

from views import View, shared_positions, window
from reuse import adjacent, rows, peaks, first_fit, REQUESTS
from orderings import orders, observe, pipeline, EDGES


class Storage(TestCase):
    def test_view_criteria(self):
        memory = list(range(64))
        for m, n, r, c in product(range(5), range(5), range(8), range(8)):
            v = View(memory, m, n, 1, r, c)
            positions = v.indices()
            self.assertEqual(v.injective(), len(set(positions)) == m * n)
            self.assertEqual(v.compact(), positions == list(range(1, 1 + m * n)))

    def test_selection(self):
        v = View(list(range(24)), 4, 6, 0, 6, 1)
        a = v.cut(slice(None), slice(1, None, 2))
        b = v.cut(slice(1, None, 2), slice(1, 5)).transpose()
        self.assertEqual(shared_positions(a, b), {7, 9, 19, 21})
        self.assertEqual(b.index(2, 1), a.index(3, 1))
        self.assertFalse(shared_positions(v, View(v.data[:], 4, 6, 0, 6, 1)))
        self.assertFalse(shared_positions(v, v.cut(slice(4, 4), slice(2, 5))))
        with self.assertRaises(IndexError):
            b.read(0, 2)
        with self.assertRaises(TypeError):
            b.index(0, 0.5)
        with self.assertRaises(ValueError):
            View(v.data, 4, 6, 1, 6, 1)

    def test_segments(self):
        for p, q in product(range(7), repeat=2):
            left = View(list(range(p)), 1, p, 0, p, 1)
            right = View(list(range(10, 10 + q)), 1, q, 0, q, 1)
            for i in range(p + q + 1):
                for j in range(i, p + q + 1):
                    self.assertEqual(
                        window(left, right, 0, i, j - i), (left.data + right.data)[i:j]
                    )
        with self.assertRaises(ValueError):
            window(left, right, 0, 0, p + q + 1)
        with self.assertRaises(TypeError):
            window(left, right, 0.5, 0, 0)

    def test_snapshot(self):
        for n in range(1, 6):
            for x in product((-1, 0, 1), repeat=n):
                self.assertEqual(adjacent(x), [a + b for a, b in zip(x, x[1:])])
        self.assertEqual(adjacent([3, 5, 7], True), [15, 12])
        args = [[2, -1, 3], [0, 0, 0]], [1, 0, -2]
        self.assertEqual(rows(*args), [[0, -4, -2], [0, -1, -3]])
        self.assertEqual(rows(*args, share_bias=True)[1], [0, -4, -2])

    def test_schedule(self):
        for jobs in product(((1, 0), (1, 3), (2, 3), (6, 1), (2, 8)), repeat=4):
            best = min(max(peaks(p)) for p in permutations(jobs))
            ordered = sorted(jobs, key=lambda j: -j[1])
            self.assertEqual(max(peaks(ordered)), best)

    def test_extent(self):
        history = list(first_fit(REQUESTS))
        for active, live, end in history:
            cells = {i for lo, hi in active.values() for i in range(lo, hi)}
            self.assertEqual(len(cells), live)
            self.assertTrue(all(0 <= i < end for i in cells))
        self.assertEqual(history[-1][1:], (9, 13))

    def test_events(self):
        ref = ((0, -4, -2), (3, -1, 1))
        self.assertEqual([observe(t) for t in orders(EDGES)], [ref] * 5)
        missing = list(orders(EDGES[:-1]))
        self.assertEqual(len(missing), 8)
        self.assertEqual(sum(observe(t) != ref for t in missing), 3)
        self.assertEqual(observe("PCRDY"), (ref[0], (9, 9, 9)))

    def test_one_shot_edges(self):
        for edges in (EDGES, EDGES[:-1], EDGES[:-1] + ("RD",)):
            expected = list(orders(edges))
            self.assertEqual(list(orders(iter(edges))), expected)
            self.assertNotIn("CDPRY", expected)

    def test_pipeline(self):
        for slots, last in [(1, 35), (2, 21), (3, 19)]:
            plan = list(pipeline(5, slots))
            self.assertEqual(plan[-1][-1][-1], last)
            for i, row in enumerate(plan):
                self.assertTrue(all(a[1] <= b[0] for a, b in zip(row, row[1:])))
                if i >= slots:
                    self.assertGreaterEqual(row[0][0], plan[i - slots][2][1])
                if i:
                    for j in range(3):
                        self.assertGreaterEqual(row[j][0], plan[i - 1][j][1])
