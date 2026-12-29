"""Two failure cases for the GCC experiment. Run with the same toolchain as native.py."""
import struct
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import native


class Native(unittest.TestCase):
    def test_unrelated_error_stops_selection(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            bad = root / "kernels.c"
            bad.write_text(native.SOURCE.read_text() +
                           "\n#if LANES == 3\n#error unexpected_error\n#endif\n")
            with patch.object(native, "SOURCE", bad):
                with self.assertRaisesRegex(RuntimeError, "unexpected_error"):
                    native.select(root, [3, 4])
            self.assertIn("not a power of two", (root/"w3/diagnostic.txt").read_text())
            self.assertFalse((root/"w4").exists())

    def test_round_inputs_before_the_add(self):
        with TemporaryDirectory() as tmp:
            lib = native.compile_one(Path(tmp), 1)
            sample = ([0.7], [0.0], [-0.6])
            actual = native.execute(lib, 1, *sample, "PQ", limit=2)
            self.assertEqual(bytes(actual), native.expected(*sample))
            self.assertNotEqual(bytes(actual), struct.pack("=f", 0.7 - 0.6))


if __name__ == "__main__":
    unittest.main()
