"""Small independent witnesses for the identities in the manual."""
from fractions import Fraction as Q
from itertools import product
from unittest import TestCase

from filters import compare
from readings import adjoint, basis, dot, fit, mv, pull, read
from windows import Windows


class Readings(TestCase):
    def test_pairing_with_two_grams(self):
        f = [2, 0, 2, 1]
        gv = [[1, 1, 0], [1, 2, 0], [0, 0, 3]]
        gw = [[2, 0, 0, 0], [0, 1, 1, 0], [0, 1, 2, 0], [0, 0, 0, 4]]
        for x, y in product(basis(3), basis(4)):
            z = adjoint(f, gv, gw, y)
            self.assertEqual(dot(read(f, x), mv(gw, y)), dot(x, mv(gv, z)))

    def test_single_pass_indices(self):
        f, x, y = [2, 0, 2], [5, -1, 7], [7, 5, 8]
        self.assertEqual(read(iter(f), x), [7, 5, 7])
        self.assertEqual(fit(3, iter(f), iter(y)), [5, 0, Q(15, 2)])
        with self.assertRaises(IndexError):
            read(iter([0, -1]), x)

    def test_weighted_mean(self):
        f = [2, 0, 2]
        gw = [[1, 0, 0], [0, 1, 0], [0, 0, 3]]
        gv = [[1, 0, 0], [0, 7, 0], [0, 0, 4]]
        for y in basis(3):
            self.assertEqual(adjoint(f, gv, gw, y), [y[1], 0, Q(y[0]+3*y[2], 4)])
        self.assertEqual(adjoint(f, gv, gw, [4, 5, 6]), [5, 0, Q(11, 2)])

    def test_cancellation(self):
        self.assertEqual(pull(3, [2, 0, 2], [1, 0, -1]), [0, 0, 0])
        self.assertEqual(fit(3, [2, 0, 2], [7, 5, 8]), [5, 0, Q(15, 2)])

    def test_composition_and_projections(self):
        for n, m in product(range(4), repeat=2):
            for f in product(range(n), repeat=m):
                for x in basis(n):
                    rx = read(f, x)
                    self.assertEqual(read(f, fit(n, f, rx)), rx)
                    self.assertEqual(fit(n, f, rx), [v if i in f else 0 for i, v in enumerate(x)])
                for y in product((-1, 0, 2), repeat=m):
                    by = fit(n, f, y)
                    py = read(f, by)
                    self.assertEqual(fit(n, f, py), by)
                    self.assertEqual(pull(n, f, [u-v for u, v in zip(y, py)]), [0]*n)
                    for i in range(n):
                        self.assertEqual(by[i], Q(sum(v for j, v in zip(f, y) if i == j),
                                                  f.count(i) or 1))
                for g in product(range(m), repeat=2):
                    self.assertEqual(pull(n, read(g, f), [3, -2]),
                                     pull(n, f, pull(m, g, [3, -2])))

    def test_complex_pairing(self):
        x, w, y = 2+3j, 1-4j, -3+2j
        self.assertEqual((w*x).conjugate()*y, x.conjugate()*(w.conjugate()*y))
        self.assertNotEqual((w*x).conjugate()*y, x.conjugate()*(w*y))


class Filters(TestCase):
    def test_windows(self):
        for n, k, s, d, l, r in product(range(7), (1, 2, 3), (1, 2, 3), (1, 2), range(3), range(3)):
            plan = Windows(n, k, s, d, l, r)
            x = list(range(1, n+1))
            padded = [0]*l + x + [0]*r
            count = max(0, 1 + (len(padded) - 1 - d*(k-1))//s)
            rows = [padded[t*s:t*s+k*d:d] for t in range(count)]
            self.assertEqual(plan.unfold(x), rows)
            v = list(range(2, 2+count))
            w = [2, -1, 3][:k]
            self.assertEqual(dot(plan.apply(x, w), v), dot(x, plan.transpose(v, w)))
            expected = [i * sum(row.count(i) for row in rows) for i in x]
            self.assertEqual(plan.fold(rows), expected)

    def test_nonzero_boundary(self):
        plan = Windows(5, 3, 2, left=1)
        x, w = [1, 2, 3, 4, 5], [2, -1, 3]
        self.assertEqual(plan.apply([0]*5, w, 5), [10, 0])
        self.assertEqual(plan.apply([2*i for i in x], w, 5), [20, 26])
        self.assertEqual(plan.apply(x, [2*i for i in w], 5), [30, 26])

    def test_output_size(self):
        v, w = [4, -1], [2, -1, 3]
        for n in (3, 4):
            plan = Windows(n, 3, 2, left=1, right=1)
            self.assertEqual(plan.transpose(v, w), [-4, 10, 1, -3][:n])

    def test_single_pass_targets(self):
        x = {divmod(i, 3): i+1 for i in range(9)}
        for targets in ([(1, 1)], x.keys()):
            args = x, (2, -1, 3), (-2, 4, 5)
            self.assertEqual(compare(*args, iter(targets)), compare(*args, targets))

    def test_partial_outputs(self):
        x = {divmod(i, 3): i+1 for i in range(9)}
        y, h, cost = compare(x, (2, -1, 3), (-2, 4, 5), [(0, 1), (1, 1)])
        self.assertEqual((y, len(h), cost), ({(0, 1): 105, (1, 1): 189}, 3, [18, 15]))
