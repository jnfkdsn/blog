import unittest
from plan import verify, bind, PAIR, INPLACE, ONE
from generate import emit


class SuccessPaths(unittest.TestCase):
    def test_transfers(self):
        self.assertEqual(len(verify(PAIR)), 5)
        for program in (ONE, INPLACE):
            self.assertIn("caller", verify(program, ("Y",))[-1])
        self.assertIn("pc = 3;", emit())

    def test_recompute_after_overwrite(self):
        prefix = INPLACE[:-1]  # c now holds Y, while a and w are still readable
        with self.assertRaisesRegex(ValueError, "holds Y, expected C"):
            verify(prefix + (("return", "c", "c"),))
        redo = prefix + (("alloc", "d"), ("dot", "a", "w", "d"), ("return", "d", "c"))
        self.assertIn("c=Y d=C -> caller", verify(redo)[-1])

    def test_versions(self):
        for bad in [PAIR[:-1], PAIR + (("free", "c"),), PAIR[1:],
                    PAIR[:1] + PAIR[2:], PAIR[:1] + PAIR, PAIR[:2] + PAIR[1:],
                    PAIR[:2] + (("free", "c"), ("alloc", "c")) + PAIR[2:],
                    PAIR[:-1] + (("return", "y", "c"),),
                    (("free", "a"),) + PAIR,
                    (("alloc", "tmp"),) + PAIR, INPLACE]:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                verify(bad)

    def test_binding(self):
        # Read-only inputs may coincide. Test every aligned overlap near C.
        front = [(4,24), (4,24), (28,8), (64,16)]
        for addr in range(40, 96, 4):
            spans = front + [(addr,16)]
            if 48 < addr < 80:
                with self.assertRaises(ValueError):
                    bind(spans)
            else:
                bind(spans)
        for tail in [(8,16), (128,12), (127,16), (2**64-16,16), (0,16)]:
            with self.assertRaises(ValueError):
                bind(front + [tail])


if __name__ == "__main__":
    unittest.main()
