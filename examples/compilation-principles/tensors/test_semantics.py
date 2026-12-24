"""Small oracles for chapters 4–7. Python 3.10+, from this directory."""
import unittest
from itertools import combinations, permutations, product
from analysis import Interval, addresses, allows_elision, analyze, box, choose, fits, plan, update
from arithmetic import bits, centered, f32, signed8, trees
from coordinates import BIAS, X, center, coords, explain, summarize, winner
from shapes import broadcast, infer, sources, width


class Coordinates(unittest.TestCase):
    def test_rank_and_empty_axes(self):
        self.assertEqual(list(coords(())), [()])
        self.assertEqual(list(coords((1,))), [(0,)])
        self.assertEqual(list(coords((2, 0, 4))), [])
        self.assertEqual(center([], BIAS), [])
        with self.assertRaises(ValueError):
            center([[]], ())

    def test_sources(self):
        y = center(X, BIAS)
        self.assertEqual(y, [[-1, -5, -2, 0], [-1, 0, -1, -1]])
        for i, j in coords((2, 4)):
            left, reads, value, best, difference = explain(X, BIAS, i, j)
            self.assertEqual(left, (i, j))
            self.assertEqual(reads, [(i, k) for k in range(4)])
            self.assertEqual(value - best[0], y[i][j])
            self.assertEqual(difference, y[i][j])
        with self.assertRaises(ValueError):
            explain(X, BIAS, -1, 0)

    def test_all_splits_and_orders(self):
        for row in product((-1, 0, 1), repeat=4):
            want = (max(row), row.index(max(row)))
            for order in permutations(range(4)):
                for end in range(5):
                    a = summarize(row, order[:end])
                    b = summarize(row, order[end:])
                    self.assertEqual(winner(a, b), want)


class Shapes(unittest.TestCase):
    def test_forward_inverse(self):
        for fixed in (False, True):
            for h in range(10):
                # Independently ask whether each axis can index this result.
                cases = {(n, p) for n, p in product(range(10), repeat=2)
                         if (n == h or (not fixed and n == 1)) and p in (h, 1)
                         and h in (n, p)}
                self.assertEqual(set(sources(h, fixed=fixed)), cases)
                for n, p in cases:
                    self.assertEqual(width(n, p, fixed=fixed), h)
        self.assertEqual(broadcast((2, 1, 4), (3, 1)), (2, 3, 4))
        self.assertEqual(broadcast((), (0, 2)), (0, 2))
        self.assertEqual(broadcast((), ()), ())

    def test_constraints(self):
        for n, p in product(range(10), repeat=2):
            if n != p and 1 not in (n, p):
                with self.assertRaises(ValueError):
                    width(n, p)
            if p not in (n, 1):
                with self.assertRaises(ValueError):
                    width(n, p, fixed=True)
        for dims in [(2, 4, 3, 8, 1), (2, 3, 3, 0, 1), (3, 0, 0, 8, 4)]:
            with self.assertRaises(ValueError):
                infer(*dims)
        self.assertEqual(infer(0, 3, 3, 1, 8)["difference"], (0, 8))
        self.assertEqual(infer(3, 0, 0, 4, 1)["max"], (3, 1))


class Arithmetic(unittest.TestCase):
    def test_rounding_sites(self):
        k = 2**24
        self.assertEqual(signed8(100 * 2), -56)
        self.assertEqual([int(f32(k + i)) for i in range(5)], [k, k, k+2, k+4, k+4])
        self.assertEqual(trees(k, 1, -k), (0, 1))
        self.assertEqual(centered([0, 1], k + 2)[1], [-2, 0])
        a, b = 1 + 2**-13, 1 - 2**-13
        self.assertEqual(f32(a*b) - 1, 0)
        self.assertEqual(f32(a*b - 1), -2**-26)
        self.assertNotEqual(bits(-0.0), bits(0.0))

    def test_bounds(self):
        for t in product(range(-2, 3), repeat=3):
            for error in product((-1, 0, 1), repeat=3):
                other = [x + delta for x, delta in zip(t, error)]
                self.assertLessEqual(abs(max(t) - max(other)), 1)
                for x, z in zip(t, other):
                    self.assertLessEqual(abs((x - max(t)) - (z - max(other))), 2)
                a, b, _ = sorted(t, reverse=True)
                if a - b > 2:
                    self.assertEqual(t.index(a), other.index(max(other)))


class Analysis(unittest.TestCase):
    def test_paths(self):
        for l, h in combinations(range(-4, 6), 2):
            paths = analyze(Interval(l, h))
            actual = {(s, choose(s)) for s in range(l, h+1)}
            recovered = {(s, pair) for pair, iv in paths for s in range(iv.lo, iv.hi+1)}
            self.assertEqual(actual, recovered)
        first, second = [analyze(Interval(0, h)) for h in (1, 2)]
        self.assertEqual(box(first), (Interval(4, 8), Interval(1, 4)))
        self.assertEqual(box(first), box(second))
        self.assertTrue(all(fits(*pair) for pair, _ in first))
        self.assertFalse(all(fits(*pair) for pair, _ in second))

    def test_interference(self):
        src = addresses(0, 4, 2)
        self.assertFalse(src & addresses(1, 4, 2))
        self.assertEqual(src & addresses(2, 4, 2), {2, 4, 6})
        for target in (1, 2):
            want = update(list(range(10)), target, snapshot=True)
            self.assertEqual(update(list(range(10)), target) == want, target == 1)
            reverse = list(range(10))
            for i in reversed(range(4)):
                reverse[2*i + target] = reverse[2*i] + 10
            self.assertEqual(reverse, want)

    def test_elision_at_join(self):
        k = 2**24
        lo, hi = (Interval(0, 1), Interval(-k, -k)), (Interval(-1, 0), Interval(k, k))
        for x, c in (lo, hi):
            self.assertTrue(allows_elision(x, c))
            for row in product(range(x.lo, x.hi + 1), repeat=3):
                self.assertEqual(centered(row, c.lo)[1], [v - max(row) for v in row])
        merged = tuple(a.merge(b) for a, b in zip(lo, hi))
        self.assertFalse(allows_elision(*merged))
        self.assertNotEqual(centered([0, 1], k)[1], [-1.0, 0.0])

    def test_plan(self):
        k = 2**24
        for lo in (-k, -2, 0, k-2):
            iv = Interval(lo, lo+2)
            for c in (-k, -k+1, -1, 0, 1, k-1, k):
                for expose in (True, False):
                    action, run = plan(iv, Interval(c, c), expose_t=expose)
                    for row in product(range(lo, lo+3), repeat=3):
                        t, y = centered(row, c)
                        self.assertEqual(run(row, c), (y, t) if expose else y)
                        if action == "subtract only":
                            self.assertEqual(y, [v - max(row) for v in row])
        unit = Interval(0, 1)
        self.assertTrue(allows_elision(unit, Interval(k-1, k-1)))
        self.assertFalse(allows_elision(unit, Interval(k, k)))
        self.assertFalse(allows_elision(Interval(-k, k), Interval(0, 0)))
        _, run = plan(unit, unit)
        for row, c in (([], 1), ([0, 2], 1), ([0, 1], 2), ([0.5], 0),
                       ([0.0, 1.0], 1), ([0, 1], 1.0)):
            with self.assertRaises(ValueError):
                run(row, c)


if __name__ == "__main__":
    unittest.main()
