"""Run from schedules/ with python3 -m unittest -v test_schedules."""
from itertools import combinations, product
import unittest

from matrix import build, example, reference
from retain import choose, grouped, scalar
from tiles import blocks, interleavings, phased, split
from windows import windows


class Schedules(unittest.TestCase):
    def test_kernel(self):
        for dims in product((0, 1, 3), (0, 1, 7, 32), (1, 2, 15, 16, 17, 33)):
            inputs = example(*dims)
            expected = reference(*inputs)
            for width in (None, 1, 4, 16, 19):
                out = build(*dims, width)(*inputs)
                self.assertEqual(out, expected)
                if dims[0] > 1:
                    out[0][0] = None
                    self.assertEqual(out[1], expected[1])
        self.assertEqual(build(2, 0, 3)([[], []], [], [5, 6, 7]), [[5, 6, 7]]*2)

    def test_bad_parameters(self):
        for params in [(0, -1, 2), (1, 0, 0), (1, 0, 1, 0), (1, 1, 2, 2.5)]:
            with self.assertRaises(ValueError):
                build(*params)
        with self.assertRaises(ValueError):
            build(1, 2, 3)(*example(1, 2, 2))
        with self.assertRaises(ValueError):
            scalar(3, lambda j: j, 4)
        with self.assertRaises(ValueError):
            grouped([], [], [], 1, 1)

    def test_coverage(self):
        for n, width in product(range(45), range(1, 24)):
            flat = [j for group in blocks(n, width) for j in group]
            self.assertEqual(flat, list(range(n)))
            for j in flat:
                q, u = divmod(j, width)
                self.assertEqual(q*width + u, j)
                self.assertLess(q, (n+width-1)//width)

    def test_reduction(self):
        self.assertEqual(split([0, 2**24, 1, -2**24], 0, 2, binary32=True)[:2], (0, 1))
        for k, width in product(range(33), range(1, 9)):
            terms = [(-1)**i*(i+1) for i in range(k)]
            carry, merged, parts = split(terms, -1, width)
            self.assertEqual(carry, sum(terms)-1)
            self.assertEqual(merged, carry)
            self.assertEqual(len(parts), (k+width-1)//width)

    def test_input_rounding(self):
        # n+1 rounds to n before cancellation, even if it arrives as the bias.
        n = 2**24
        for terms, bias in (([-n, n+1], 0), ([-n], n+1)):
            self.assertEqual(split(terms, bias, 2)[:2], (1, 1))
            self.assertEqual(split(terms, bias, 2, binary32=True)[:2], (0, 0))
        self.assertEqual(split([n, -(n+1)], 0, 2, binary32=True), (0, 0, [0]))
        self.assertEqual(split([], n+1, 2, binary32=True), (n, n, []))

    def test_read_then_write(self):
        totals = [s for _, s in interleavings(5, -4)]
        self.assertCountEqual(totals, [1, 1, 5, 5, -4, -4])

    def test_join(self):
        self.assertEqual(phased([], [], [-5, -2, -7], 2), ([-2, -7], [-3, 0, -5]))
        for k, n, width in product((0, 7, 32), (1, 7, 8, 17), (1, 2, 8, 16, 32)):
            a, w, b = example(3, k, n)
            for row, t in zip(a, reference(a, w, b)):
                h, y = phased(row, w, b, width)
                self.assertEqual(max(h), max(t))
                self.assertEqual(y, [v-max(t) for v in t])

    def test_window_lifetime(self):
        for length, width, carry in product(range(1, 19), range(1, 11), (False, True)):
            x = list(range(length+1))
            y, calls = windows(x, width, carry=carry)
            self.assertEqual(y, [j*j+(j+1)**2 for j in range(length)])
            self.assertEqual(sum(map(len, calls)), length + (1 if carry else len(calls)))

    def test_borrow(self):
        for n in (1, 3, 16, 17):
            for keep, pair in product(range(n+1), (False, True)):
                expected = [-1 - j%5 for j in range(n)]
                calls = []

                def score(j):
                    calls.append(j)
                    return expected[j]
                result = scalar(n, score, keep, pair)
                y = result[0] if pair else result
                self.assertEqual(calls, list(range(n))+list(range(keep, n)))
                self.assertEqual(y, [v-max(expected) for v in expected])
                if pair:
                    y[0] = 10
                    self.assertEqual(result[1], expected)

    def test_minimum_work(self):
        # Enumerate every subset of whole groups, independent of choose().
        for n, width in product(range(1, 11), range(1, 12)):
            a, w, b = example(1, 7, n)
            t = reference(a, w, b)[0]
            groups = list(blocks(n, width))
            sizes = [sum(map(len, subset)) for i in range(len(groups)+1)
                     for subset in combinations(groups, i)]
            for budget in range(n+2):
                optimum = max(s for s in sizes if s <= budget)
                plan = choose(n, width, budget)
                self.assertEqual(sum(len(groups[q]) for q in plan), optimum)
                y, calls, work = grouped(a[0], w, b, width, budget)
                self.assertEqual(y, [v-max(t) for v in t])
                self.assertEqual(work, 2*n-optimum)
                self.assertEqual(len(calls), 2*len(groups)-len(plan))


if __name__ == "__main__":
    unittest.main()
