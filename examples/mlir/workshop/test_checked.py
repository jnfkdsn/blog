"""The public checks exercise the front end and observer, never a compiled solution."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from frontend import Invalid, MAX, MIN, Unsupported, bind
from native import CheckError, request
from scalar import PROGRAMS, link_and_call, observations, verify_rows


def program(name):
    path = PROGRAMS[name]
    return bind(path.read_text(encoding="utf-8"), path.name, checked=True)


class CheckedSource(unittest.TestCase):
    def test_inputs(self):
        for name in PROGRAMS:
            p = program(name)
            self.assertEqual(p.document["version"], 2)
            for pair in p.inputs():
                value, events = p.observe(*pair)
                self.assertTrue(type(value) is int or value == "overflow")
                self.assertLessEqual(len(events), 64)

    def test_function_local_numbers(self):
        module = program("step").document
        lift, step = module["functions"]
        self.assertEqual(module["entry"], "step")
        self.assertEqual(lift["params"], [{"id": 0, "type": "i32"}])
        self.assertEqual(step["params"][0], {"id": 0, "type": "bool"})
        call = step["body"][1]["yes"][0]["rhs"]
        self.assertEqual((call["op"], call["callee"], call["args"][0]["id"]), ("invoke", "lift", 1))
        self.assertEqual(program("twice").observe(1, MAX - 1), ("overflow", [MAX - 1, MAX]))

    def test_log_prefix(self):
        for name, events in (("before", [MAX]), ("after", []), ("unused", []),
                             ("left", [MAX]), ("callee", [3, MAX])):
            with self.subTest(name=name):
                self.assertEqual(program(name).observe(1, MAX), ("overflow", events))
        self.assertEqual(program("unused").observe(0, 8), (6, [6]))

    def test_boundaries(self):
        self.assertEqual(program("double").observe(0, MIN // 2), (MIN, []))
        self.assertEqual(program("double").observe(1, MIN // 2 - 1), ("overflow", []))
        self.assertEqual(program("step").observe(0, MAX), ("overflow", [3]))
        self.assertEqual(program("step").observe(0, MAX - 1), (MAX, [3, MAX]))
        self.assertEqual(program("path").observe(0, MAX), ("overflow", []))
        self.assertEqual(program("path").observe(1, MAX), (32, [32]))
        for name, value in (("step", 32), ("edge", MAX), ("higher", "overflow"),
                            ("more", "overflow"), ("step", 32)):
            self.assertEqual(program(name).observe(1, MAX)[0], value)

    def test_diagnostics(self):
        entry = "fn go(c: bool, x: i32) -> i32 { return x }"
        for other in ("fn self(z: i32) -> i32 { return self(z) }",
                      "fn back(z: i32) -> i32 { return go(false,z) }",
                      "fn aux(y: bool) -> i32 { return 1 }", entry.replace("go", "other")):
            with self.subTest(fn=other), self.assertRaises(Unsupported):
                bind(entry + "\n" + other, "unsupported", checked=True)
        with self.assertRaises(Invalid):
            bind(entry.replace("return x", "return c + x"), "invalid", checked=True)
        with self.assertRaises(Unsupported):
            bind("fn add(c: bool, x: i32) -> i32 { return x + 1 }", "v1")

    def test_budget(self):
        p = bind("fn many(c: bool, x: i32) -> i32 {" + "outside(x)\n" * 65 +
                 "return x }", "many", checked=True)
        with self.assertRaisesRegex(CheckError, "64"):
            observations(p, [(1, 7)])


class CheckedHost(unittest.TestCase):
    def test_correct_and_corrupt_rows(self):
        rows = observations(program("step"), [(1, MAX), (0, MAX)])
        valid = "0 32 3 32\n0 32 3 32\n1 -177 3\n1 503 3\n"
        verify_rows(rows, valid)
        for bad in ("1 0 3", "0 503 3", "1 503", "1 503 3 32", "1 -177 3", "2 503 3", ""):
            with self.subTest(line=bad), self.assertRaises(CheckError):
                verify_rows(rows, valid.replace("1 503 3", bad))
        with self.assertRaises(CheckError):
            verify_rows(rows, valid.replace("3 32", "32 3"))
        with self.assertRaises(CheckError):
            verify_rows(rows, valid + valid)

    def test_response_requires_both_files(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "tree.json"
            source.write_text("{}")

            def reply(cmd, stdin, stderr_file):
                req = json.loads(stdin)
                self.assertEqual(set(req), {"version", "stage", "entry", "mode", "input", "output_dir"})
                self.assertEqual((req["version"], req["mode"]), (2, "baseline"))
                out = Path(req["output_dir"])
                (out / "demo.o").write_bytes(b"object")
                (out / "snapshot.mlir").write_bytes(b"module {}")
                stderr_file.touch()
                return json.dumps({"artifact": "demo.o", "checkpoint": path})

            for i, path in enumerate(("snapshot.mlir", "missing.mlir", "../input.json", "demo.o")):
                with patch("native.run", side_effect=reply):
                    params = (["demo"], "scalar", "step", source, root / str(i))
                    if i == 0:
                        self.assertEqual(request(*params, version=2, mode="baseline"),
                                         (b"object", b"module {}"))
                    else:
                        with self.assertRaises(CheckError):
                            request(*params, version=2, mode="baseline")

    def test_text_is_not_an_object(self):
        with self.assertRaises(CheckError):
            link_and_call(b"module {}", None, [])


if __name__ == "__main__":
    unittest.main()
