from fractions import Fraction
from unittest import TestCase

from schedule import EARLY, KEEP, REDO, simulate
from step import step, trajectory
from weights import A, BIAS, W, Weights, pack, packed_layer, reference


class StateTests(TestCase):
    def test_all_updates_and_retained_outputs(self):
        w = [row.copy() for row in W]
        cache = Weights(w)
        held = []
        for i in range(3):
            for j in range(2):
                for value in (-3, 0, 4):
                    w[i][j] = value
                    cache.set(i, j, value)
                    for x in (A, A[::-1]):
                        y = cache.predict(x, BIAS)
                        held.append((y, reference(x, w, BIAS)[1]))
                    for output, expected in held:
                        self.assertEqual(output, expected)
        self.assertEqual(cache.rebuilds, 18)

    def test_snapshot_and_user_write(self):
        w = [row.copy() for row in W]
        cache = Weights(w)
        y = cache.predict(A, BIAS)
        w[2][1] = 0
        y[0][1] = -99
        self.assertEqual(cache.predict(A, BIAS), reference(A, W, BIAS)[1])
        self.assertNotEqual(cache.predict(A, BIAS), packed_layer(A, pack(w), BIAS))

    def test_central_difference(self):
        # Central difference is exact for this quadratic over the rationals.
        h = Fraction(1, 7)
        for w in range(-3, 4):
            for x in range(-3, 4):
                loss = lambda u, v: (u * v - 4)**2 / Fraction(2)
                result = step(w, x, 4)
                self.assertEqual(result.dx, (loss(w, x+h)-loss(w, x-h))/(2*h))
                self.assertEqual(result.next_w, w-(loss(w+h, x)-loss(w-h, x))/(8*h))

    def test_different_observers(self):
        a, b = trajectory()
        early, early2 = trajectory("early")
        lost, lost2 = trajectory("discard")
        self.assertEqual([a.z, b.z], [early.z, early2.z])
        self.assertNotEqual(a.dx, early.dx)
        self.assertEqual((a.z, a.loss, a.dx), (lost.z, lost.loss, lost.dx))
        self.assertNotEqual(b.z, lost2.z)

    def test_live_at_allocation(self):
        expected = ((KEEP, [4, 5, 11, 11, 6]), (REDO, [4, 5, 7, 7, 5, 6]),
                    (EARLY, [4, 5, 7, 10, 11, 6]))
        for plan, spaces in expected:
            self.assertEqual([e.space for e in simulate(plan)], spaces)

    def test_missing_dependencies_and_impossible_carry(self):
        for last in (("d", "e"), ("ad", "e")):
            with self.assertRaises(ValueError):
                simulate(REDO[:-1] + (last,))
