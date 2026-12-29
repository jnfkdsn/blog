"""Checks for the supplied interface. No MLIR installation or reader solution needed."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from check import NEGATIVE, SOURCES
from frontend import HERE, MAX, MIN, Invalid, Unsupported, bind
from native import CheckError, artifact, check_signature, request, verify


def program(key):
    path = (SOURCES | NEGATIVE)[key]
    return bind(path.read_text(encoding="utf-8"), path.name)


class SourceTests(unittest.TestCase):
    def test_all_inputs(self):
        for key in SOURCES:
            p = program(key)
            for flag, x in p.inputs():
                value, events = p.observe(flag, x)
                self.assertIs(type(value), int)
                self.assertLessEqual(len(events), 64)

    def test_public_tree(self):
        sample = (HERE / "cases/update.json").read_text(encoding="utf-8")
        self.assertEqual(program("update").document, json.loads(sample))

    def test_shadow_vs_update(self):
        for key, ident, value in (("shadow", 2, 10), ("update", 1, 7)):
            p = program(key)
            branch, ret = p.document["functions"][0]["body"]
            self.assertEqual(branch["yes"][0]["id"], ident)
            self.assertEqual(ret["args"][0]["id"], 1)
            self.assertEqual(p.observe(1, 10), (value, [7]))
            self.assertEqual(p.observe(0, 10), (10, []))

    def test_nested_and_ordered(self):
        p = program("names")
        stmt = p.document["functions"][0]["body"][1]["yes"][0]
        self.assertEqual((stmt["id"], stmt["rhs"]["id"]), (3, 1))
        self.assertEqual(p.observe(1, -3), (4, [-3]))
        self.assertEqual(program("order").observe(0, -3), (1, [-3, 0, 1, 1]))

    def test_negative(self):
        with self.assertRaises(Invalid):
            program("illtyped")
        with self.assertRaises(Unsupported):
            program("later")
        with self.assertRaises(Invalid):
            bind("fn incomplete(", "bad")
        for statement in ("if b { return 2 }", "while b { b = false }"):
            with self.assertRaises(Unsupported):
                bind("fn f(b: bool, n: i32) -> i32 { " + statement + " return n }", "valid")

    def test_new_program(self):
        text = f"fn q(a: bool, b: i32) -> i32 {{ if b > {MAX} {{ b = {MIN} }} return b }}"
        p = bind(text, "q.toy")
        cond = p.document["functions"][0]["body"][0]["condition"]
        self.assertEqual(text[slice(*cond["span"])], f"b > {MAX}")
        self.assertIn((1, MAX - 1), p.inputs())
        self.assertTrue(all(MIN <= x <= MAX for _, x in p.inputs()))


class InterfaceTests(unittest.TestCase):
    def test_exact_request(self):
        with TemporaryDirectory() as tmp, patch("native.subprocess.run") as process:
            process.return_value.returncode = 0
            process.return_value.stdout = '{"error":"stop"}'
            process.return_value.stderr = ""
            folder = Path(tmp) / "emit"
            with self.assertRaisesRegex(CheckError, "stop"):
                request(["my-tool"], "emit", "update", HERE / "cases/update.json", folder)
            payload = (folder / "request.json").read_text(encoding="utf-8")
            self.assertEqual(payload, process.call_args.kwargs["input"])
            self.assertEqual(len(payload.splitlines()), 1)
            self.assertEqual(set(json.loads(payload)), {"version", "stage", "entry", "input", "output_dir"})

    def test_artifact(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp) / "out"
            folder.mkdir()
            (folder / "p.mlir").write_text("module {}")
            (folder.parent / "old.mlir").write_text("module {}")
            (folder / "empty.mlir").touch()
            self.assertEqual(artifact('{"artifact":"p.mlir"}', folder), b"module {}")
            for response in ("", "null", "{}", '{"error":"unimplemented"}',
                             '{"artifact":"missing.mlir"}', '{"artifact":"empty.mlir"}',
                             '{"artifact":"../old.mlir"}'):
                with self.subTest(response=response), self.assertRaises(CheckError):
                    artifact(response, folder)

    def test_interface(self):
        ir = "declare i32 @outside(i32)\ndefine i32 @ws_value(i32 %0, i32 %1) {\n"
        check_signature(ir)
        for wrong in ("i1 %0", "i64 %0", "i32 %0, i32 %2"):
            with self.assertRaises(CheckError):
                check_signature(ir.replace("i32 %0", wrong))
        with self.assertRaises(CheckError):
            check_signature(ir.replace("@outside(i32)", "@outside(i1)"))

    def test_attributes_vs_calling_convention(self):
        ir = ("declare i32 @outside(i32) #1\n"
              "define i32 @ws_value(i32 %0, i32 %1) #0 {\n")
        check_signature(ir)
        with self.assertRaises(CheckError):
            check_signature(ir.replace("define i32", "define fastcc i32"))
        with self.assertRaises(CheckError):
            check_signature(ir.replace("declare", "define"))

    def test_missing_call(self):
        with TemporaryDirectory() as tmp, patch("native.run", return_value="31\n"):
            with self.assertRaisesRegex(CheckError, r"calls=\[32\]"):
                verify(Path(tmp), [(1, 32)], [(31, [32])])


if __name__ == "__main__":
    unittest.main()
