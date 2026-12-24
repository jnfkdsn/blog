import unittest
from itertools import product
from labels import table, strict
from orders import compare, interface
from terms import A, B, W, trace


class TestContractions(unittest.TestCase):
    def test_empty(self):
        a = table((2, 0), [])
        self.assertEqual(strict('ij->i', a), table((2,), [0, 0]))
        self.assertEqual(strict('ij->j', a), table((0,), []))
        self.assertEqual(strict('ij->', a), table((), [0]))
        self.assertEqual(trace([[], []], [], [], 2, 10), [10]*4)

    def test_empty_product(self):
        s = table((), [7])
        self.assertEqual(strict('->', s), s)
        for shape in [(2**64, 0), (0, 2**64)]:
            self.assertEqual(strict('ij->', table(shape, [])), table((), [0]))

    def test_label(self):
        v = table((2,), [1, 2])
        for word in ['i->ii', 'i->j', 'i', 'i,i->i', 'ii->i', '...i->i', 'i,->']:
            with self.assertRaises(ValueError):
                strict(word, v)
        with self.assertRaises(ValueError):
            strict('i,i->i', v, table((1,), [1]))
        with self.assertRaises(ValueError):
            strict('ii->i', table((1, 2), [1, 2]))

    def test_diagonal(self):
        a = table((3, 3), range(1, 10))
        self.assertEqual(strict('ii->i', a), table((3,), [1, 5, 9]))
        self.assertEqual(strict('ii->', a), table((), [15]))
        self.assertEqual(strict(',ij->ji', table((), [2]), a),
                         table((3, 3), [2, 8, 14, 4, 10, 16, 6, 12, 18]))

    def test_boundaries(self):
        self.assertEqual(interface(['ij', 'jk', 'j'], 'ik', [0, 1]), ('ijk', ''))
        self.assertEqual(interface(['ij', 'jk', 'kl', 'lm'], 'im', [1, 2]), ('jl', 'k'))
        self.assertEqual(compare(10, 100, 5, 50), [('AB', 7500, 50), ('BC', 75000, 5000)])

    def test_orders(self):
        self.assertEqual(trace(A, B, W, 2, 10), [18, 31, 13, 18])
        for m, r, n in product(range(4), repeat=3):
            a = [[i+j for j in range(r)] for i in range(m)]
            b = [[j-k for k in range(n)] for j in range(r)]
            self.assertEqual(len(trace(a, b, list(range(r)), n, -1)), m*n)
