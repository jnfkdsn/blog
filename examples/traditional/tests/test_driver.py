"""Exercise the documented CLI from the project root, without a compiler toolchain."""
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from toycc import driver

ROOT = Path(__file__).resolve().parents[1]
MARK = "programs/mark.toy"


class Driver(unittest.TestCase):
    def invoke(self, *args, status=0):
        proc = subprocess.run([sys.executable, "-B", "-m", "toycc", *args], cwd=ROOT,
                              text=True, capture_output=True, timeout=15)
        self.assertEqual(proc.returncode, status, (args, proc.stderr))
        return proc.stdout

    def test_representations(self):
        for emit, expected in (("tokens", "Token("), ("ast", "id mark"),
                               ("cfg", "addr t0 v0 0"), ("ssa", "mark sealed"),
                               ("asm", ".globl toy_fn_mark")):
            with self.subTest(emit=emit):
                self.assertIn(expected, self.invoke(MARK, "--emit", emit))

    def test_standalone_driver(self):
        text = (ROOT / MARK).read_text()
        _, functions = driver.read_module(text)
        for method in ("idf", "sealed"):
            expected = driver.assembly(functions, method=method, opt=True, registers=0)
            actual = self.invoke(MARK, "--emit", "asm", "--method", method, "--opt", "--regs", "0")
            self.assertEqual(actual, expected)

    def test_invalid_combinations_leave_input_intact(self):
        with TemporaryDirectory() as tmp:
            copy = Path(tmp) / "input.toy"
            text = (ROOT / MARK).read_text()
            copy.write_text(text)
            for args in (("--emit", "asm", "-o", copy), ("--emit", "ast", "--opt"),
                         ("--emit", "ssa", "--trace"), ("--regs", "1")):
                self.invoke(copy, *args, status=2)
            self.assertEqual(copy.read_text(), text)

    def test_diagnostics(self):
        self.assertTrue(self.invoke("programs/errors.toy", "--emit", "ast", status=1))
        self.assertTrue(self.invoke("programs/type-error.toy", "--emit", "cfg", status=1))
