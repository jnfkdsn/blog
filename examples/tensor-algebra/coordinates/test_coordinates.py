"""随文实验的边界和恒等式。独立题不用这里的程序验收。"""
from itertools import product
from math import prod
import unittest

from bounds import eager_shift, shift, windows
from merge import differences, digit_action, grouped, scatter, then
from trace_read import broadcast, coordinates, direct, transpose_slice


class Coordinates(unittest.TestCase):
    def test_scalar_and_empty(self):
        self.assertEqual(coordinates(()), [()])
        for shape in product(range(4), repeat=3):
            points = coordinates(shape)
            self.assertEqual(len(points), prod(shape))
            self.assertEqual(points, list(product(*map(range, shape))))

    def test_compose_maps(self):
        for m, n in product(range(8), repeat=2):
            x = {u: u for u in coordinates((m, n))}
            target = transpose_slice(x, m, n)
            self.assertEqual(direct(x, m, n), target)
            if target:
                self.assertNotEqual(direct(x, m, n, start=0), target)

    def test_broadcast(self):
        self.assertEqual(broadcast((), (1, 0)), (1, 0))
        self.assertEqual(broadcast((0, 2), (1, 2)), (0, 2))
        self.assertEqual(broadcast((2, 1), (3,)), (2, 3))
        with self.assertRaises(ValueError):
            broadcast((0, 2), (0, 3))

    def test_guard(self):
        log = []
        self.assertEqual(shift([], log), [])
        self.assertEqual(shift([7, 8, 9], log), [0, 7, 8])
        self.assertEqual(log, [0, 1])
        log.clear()
        with self.assertRaises(IndexError):
            eager_shift([7, 8, 9], log)
        self.assertEqual(log, [-1])

    def test_windows(self):
        x = [3, 13, 5, 17, 7, 19, 11, 23, 29]
        _, rows, count = windows(x, 2, 2, 2)
        self.assertEqual(count, {0: 2, 2: 3, 4: 2, 6: 1})
        self.assertEqual(list(map(sum, rows)), [8, 15, 23])
        for n, s, d, p in product(range(10), range(1, 4), range(1, 4), range(10)):
            _, values, count = windows(x[:n], s, d, p)
            total = sum(x[i] * k for i, k in count.items())
            self.assertEqual(sum(map(sum, values)), total)
            self.assertTrue(all(0 <= i < n for i in count))

    def test_scatter(self):
        args = ([10, 20, 30], [2, 0, 2], [4, 5, 6])
        self.assertEqual(scatter(*args, add=False), [5, 20, 6])
        self.assertEqual(scatter(*args, add=True), [15, 20, 40])
        self.assertEqual(scatter([1], [], [], add=True), [1])
        with self.assertRaises(IndexError):
            scatter([1], [-1], [2], add=True)

    def test_two_levels(self):
        for f in product(range(2), repeat=3):
            for g in product(range(3), repeat=3):
                y = [2, -3, 5]
                left = grouped(grouped(y, g, 3, 0), f, 2, 0)
                right = grouped(y, [f[i] for i in g], 2, 0)
                self.assertEqual(left, right)
        logs = grouped("abc", [0, 1, 0], 3, "")
        self.assertEqual(grouped(logs, [1, 1, 0], 2, ""), ["", "acb"])
        self.assertEqual(grouped("abc", [1, 1, 1], 2, ""), ["", "abc"])

    def test_digits(self):
        for word in ["", "04", "2304", "00000120"]:
            for i in range(len(word)+1):
                a, b = then(digit_action(word[:i]), digit_action(word[i:]))
                for start in [0, 7]:
                    self.assertEqual(a*start+b, int(str(start)+word))

    def test_rounding(self):
        for exp, answer in enumerate([1, 2, 0, 0], start=24):
            exact, _, total, ends = differences(exp)
            self.assertEqual((sum(exact), total, ends), (1, answer, 1))


if __name__ == "__main__":
    unittest.main()
