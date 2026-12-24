import itertools as it
import math
import unittest
from walks import EDGES, SYSTEMS, COST, COUNT, power, adjacency, plus
from zeros import bits, choice, accumulate
from graph import evaluate, groups, channels, EDGES as LINES, X


class TestAlgebras(unittest.TestCase):
    def test_actual_walks(self):
        for s in SYSTEMS:
            a = adjacency(s, iter(EDGES), 4)
            self.assertEqual(power(s, a, 0), adjacency(s, [(i, i, s.one) for i in range(4)], 4))
            for k in (1, 2, 3):
                buckets = [[[] for _ in range(4)] for _ in range(4)]
                for path in it.product(EDGES, repeat=k):
                    if all(x[1] == y[0] for x, y in zip(path, path[1:])):
                        w = path[0][0], path[-1][1]
                        buckets[w[0]][w[1]].append(sum(z[2] for z in path))
                expected = [[[len(v), bool(v), min(v, default=math.inf), max(v, default=-math.inf)]
                             [SYSTEMS.index(s)] for v in row] for row in buckets]
                self.assertEqual(power(s, a, k), expected)

    def test_padding(self):
        for s in SYSTEMS:
            a = adjacency(s, [(0, 1, 0)], 2)
            unit = power(s, a, 0)
            padded = power(s, plus(s, unit, a), 2)
            self.assertEqual(padded[0][1], 2 if s == COUNT else a[0][1])
        self.assertEqual(power(COST, adjacency(COST, EDGES, 4), 2)[0][0], math.inf)

    def test_order(self):
        v = 2**24
        self.assertEqual([accumulate(x) for x in [[v, -v, 1], [v, 1, -v]]], [1, 0])
        self.assertNotEqual(bits(-0.), bits(-0.+0.))

    def test_common(self):
        for row in it.product([-1, 0, 1], repeat=6):
            a, b, cols = choice([row[:3], row[3:]])
            self.assertEqual(a == b, bool(cols))
            self.assertLessEqual(a, b)

    def test_channels(self):
        x = list(zip(X, [2, 1, 0, -1]))
        self.assertEqual(channels(map(iter, x), iter([1, 2]))[-1], [-3, 15, -12, 0])
        self.assertEqual(channels([[] for _ in X], []), ([0]*4, [()]*4, [0]*4, [0]*4))

    def test_kernel(self):
        for weights in it.product([0, 1, 2], repeat=4):
            e = [(s, t, w) for (s, t, _), w in zip(LINES, weights)]
            for x in it.product([0, 1], repeat=4):
                d, z, y, energy, lap = evaluate(iter(e), iter(x))
                constant = all(len({x[i] for i in group}) == 1 for group in groups(e, 4))
                self.assertEqual(energy == 0, constant)
                self.assertEqual(not any(y), constant)
                self.assertEqual(evaluate([(t, s, w) for s, t, w in e], x)[2:], (y, energy, lap))
        self.assertEqual(evaluate(LINES, X)[2:4], ([-9, 15, -6, 0], 39))
        self.assertEqual(evaluate([], X)[3], 0)
