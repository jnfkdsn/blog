import unittest
from itertools import product
from factors import split, sums, multiply, f32
from maps import compare, kron


class TestProducts(unittest.TestCase):
    def test_axis_order(self):
        for r, s in product(range(1, 5), repeat=2):
            x = [[i*s+j for j in range(s)] for i in range(r)]
            compare(x, [[v**k for v in range(r)] for k in range(2)],
                    [[v**k for v in range(s)] for k in range(3)])

    def test_one_pass(self):
        a, b = [[1, -1], [2, 1]], [[1, 0, 2], [0, 1, -1]]
        self.assertEqual(kron(map(iter, a), map(iter, b)), kron(a, b))
        self.assertEqual(compare(map(iter, b), iter(a), iter(b)), compare(b, a, b))

    def test_pivot(self):
        for a, b, c, d in product(range(-2, 3), repeat=4):
            self.assertEqual(split([[a, b], [c, d]]) is not None, a*d == b*c)
        self.assertIsNone(split([[0, 0, 0], [0, 1, 1], [1, 0, 1]]))

    def test_exact(self):
        for x in product(range(-3, 4), repeat=4):
            left, right = multiply(*x)
            self.assertEqual(left, right)

    def test_round(self):
        self.assertEqual(sums(2**24), (1, 1))
        self.assertEqual(sums(-2**24), (1, 0))
        direct, three = multiply(2**24, 1, 2**24, 1, f32)
        self.assertEqual((direct[1], three[1]), (2**25, -1))
