import unittest
from chain import plan, recover, trees, evaluate
from estimate import example, counts, multiply
from itertools import product
from labels import table, strict
from orders import compare, interface
from terms import A, B, W, trace


class TestContractions(unittest.TestCase):
    def test_complete_chains(self):
        for n in range(1, 6):
            all_trees = list(trees(tuple(range(1, n+1))))
            self.assertEqual(len(all_trees), (1, 1, 2, 5, 14)[n-1])
            for dims in product((0, 1, 3), repeat=n+1):
                cost, split = plan(dims)
                best = min(evaluate(dims, t)[2] for t in all_trees)
                self.assertEqual(cost[1, n], best)
                tree = recover(split, 1, n)
                self.assertIn(tree, all_trees)
                self.assertEqual(evaluate(dims, tree), (dims[0], dims[-1], best))

    def test_plan(self):
        cost, split = plan((8, 16, 2, 12, 5))
        self.assertEqual(cost[1, 4], 456)
        self.assertEqual(recover(split, 1, 4), ((1, 2), (3, 4)))
        self.assertEqual(plan((2, 2, 2, 2))[1][1, 3], 1)
        for dims in ((), (2,), (2, -1), (3, 1.2)):
            with self.assertRaises(ValueError):
                plan(dims)

    def test_support_orders(self):
        for swap, expected in [(False, (17, 16, 81)), (True, (8, 7, 36))]:
            a, b, c = example(4, swap)
            ab, p = multiply(a, b)
            bc, q = multiply(b, c)
            x, r = multiply(ab, c)
            y, s = multiply(a, bc)
            self.assertEqual(x, y)
            self.assertEqual(counts(a, b), (p, 20))
            self.assertEqual((p, len(ab), p+r), expected)
            self.assertEqual((len(bc), q, s), (8, 20, 20))

    def test_degree_bounds(self):
        supports = [{ij: 1 for ij, bit in zip(product(range(2), repeat=2), bits) if bit}
                    for bits in product(range(2), repeat=4)]
        for a, b in product(supports, repeat=2):
            out, p = multiply(a, b)
            matches, bound = counts(a, b)
            self.assertEqual(p, matches)
            self.assertLessEqual(len(out), p)
            self.assertLessEqual(p, bound)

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
