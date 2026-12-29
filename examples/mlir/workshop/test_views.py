"""Check source and host boundaries without supplying any reader transformations."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from array_host import compare, decode, encode
from arrays import CASES, arguments, main
from frontend import Invalid, Unsupported, MAX, bind
from native import CheckError, request
from views import SEEDS, crossings, reference, trials, validate, walk


def program(name="sweep"):
    path = CASES[name]
    return bind(path.read_text(encoding="utf-8"), path.name, views=True)


def run(name, *labels):
    cases = trials()
    return reference(program(name), [cases[key] for key in labels], seeds=(-177,))


class Views(unittest.TestCase):
    def test_scalar_limit_includes_exit_test(self):
        source = CASES["count"].read_text()
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "many.toy"
            argv = ["arrays.py", "--source", "--input", str(path), "--at", "1", "0"]
            with patch("sys.argv", argv), patch("builtins.print") as display:
                path.write_text(source.replace("end = 3", "end = 63"))
                main(arguments())
                self.assertIn("-> 63", display.call_args.args[0])
                path.write_text(source.replace("end = 3", "end = 64"))
                with self.assertRaisesRegex(CheckError, "64 条事件"):
                    main(arguments())

    def test_loop_and_address(self):
        fn = program().document["functions"][1]
        loop = fn["body"][1]
        self.assertEqual((fn["name"], loop["op"]), ("sweep", "while"))
        address, rhs = loop["body"][0]["args"]
        self.assertEqual((address["op"], address["type"]), ("addr", "place(i32)"))
        self.assertEqual([node["id"] for node in address["args"]], [1, 3])
        load = rhs["args"][0]
        self.assertEqual((rhs["callee"], load["op"]), ("lift", "load"))
        self.assertEqual([node["id"] for node in load["args"][0]["args"]], [0, 3])
        self.assertEqual(program("renamed").document["entry"], "collect")

    def test_subsets(self):
        source = CASES["count"].read_text()
        with self.assertRaises(Unsupported):
            bind(source, "old", checked=True)
        for body in ("while false {}", "if c { while false {} }", "break", "continue"):
            with self.subTest(body=body), self.assertRaises(Unsupported):
                bind(source.replace("x = x + 1", body), "unsupported", views=True)
        with self.assertRaises(Invalid):
            bind(CASES["sweep"].read_text().replace("b[i] =", "b ="), "bad", views=True)

    def test_condition_events(self):
        p = program("count")
        self.assertEqual(p.observe(0, 7), (7, [0]))
        self.assertEqual(p.observe(1, 7), (10, [0, 1, 2, 3]))
        self.assertEqual(p.observe(1, MAX - 1), ("overflow", [0, 1]))

    def test_shared_allocations(self):
        rows = run("sweep", "forward", "reverse", "same", "split", "reuse")
        self.assertEqual([r["blocks"][0] for r in rows], [
            [2, 3, 4, 5], [10, 8, 1, 0], [3, 10, 8, 0], [2, 9, 7, 3, 10, 8],
            [3, 10, 8, 0], [4, 11, 9, 0]])
        self.assertEqual(rows[-1]["call"], 2)

    def test_first_failure(self):
        rows = run("prefix", "short-b", "full", "short-a")
        self.assertEqual([(v["status"], v["events"]) for v in rows],
                         [(2, [2]), (1, [2, MAX]), (2, [2])])
        for v in rows:
            self.assertEqual((v["slot"], v["blocks"]), (-177, [[2, MAX, 3, 0]]))
        row, = run("indices", "short-b")
        self.assertEqual(row["events"], [0, 2, 1])

    def test_zero_and_tail(self):
        negative, zero, empty, tail = run("sweep", "negative", "zero", "empty", "tail")
        self.assertEqual([r["status"] for r in (negative, zero, empty)], [0, 0, 2])
        self.assertEqual([r["slot"] for r in (negative, zero)], [0, 0])
        self.assertEqual(tail["blocks"][1], [8, 3, 19, 32, 23, 11])
        other, = run("renamed", "tail")
        self.assertEqual(other["blocks"][1], [8, 4, 19, 19, 23, 11])

    def test_changed_body(self):
        safe, risk, logged, extra = [run(k, "full")[0] for k in ("sweep", "risk", "logged", "extra")]
        self.assertEqual((safe["status"], risk["status"]), (0, 1))
        self.assertEqual((safe["blocks"], logged["events"]), (logged["blocks"], [2, 31]))
        self.assertEqual(extra["blocks"][0][0], 0)

    def test_data_for_figure(self):
        data = walk(program())
        self.assertEqual(data, json.loads(CASES["sweep"].with_name("walk.json").read_text()))
        for t in data:
            seq, snap = t["sequential"], t["snapshot"]
            if t["name"] == "forward":
                self.assertEqual([seq[1]["value"], snap[1]["value"]], [3, 9])
            else:
                self.assertEqual(seq, snap)

    def test_metadata(self):
        t = trials()["forward"]
        for bad in ({"a": [-1, 0, 0]}, {"b": [1, 0, 1]}, {"b": [0, 1, 4]},
                    {"a": [0, -1, 3]}, {"a": [0, 0, MAX]}, {"blocks": [[True]]},
                    {"n": True}, {"n": MAX + 1}, {"repeat": 0}):
            with self.subTest(bad=bad), self.assertRaises(CheckError):
                validate(dict(t, **bad))
        validate(trials()["short-b"])


class Host(unittest.TestCase):
    def test_storage_and_order(self):
        suite = [trials()["reuse"]]
        self.assertEqual(encode(suite).splitlines(),
                         [f"1 4 2 9 7 0 0 0 3 0 0 3 3 {seed} 2" for seed in SEEDS])
        row = run("prefix", "short-b")[0]
        valid = "2 -177 0 0 1 2 2 2147483647 3 0"
        compare([row], [decode(valid, row)], False, False)
        for bad in ("2 -177 0 0 0 2 2147483647 3 0", "2 -177 0 0 1 2 2 2147483647 3 9",
                    "2 -177 0 0 1 2 2 2147483647 0 0", valid+" 0", valid[:-2],
                    valid.replace("-177", "0"), valid.replace("2 -177", "1 -177")):
            with self.subTest(line=bad), self.assertRaises(CheckError):
                compare([row], [decode(bad, row)], False, False)

    def test_path_evidence(self):
        suite = crossings(257)
        self.assertEqual(suite[0]["blocks"], suite[1]["blocks"])
        for t in suite:
            n = t["n"]
            ident, start, length = t["b"]
            self.assertEqual((t["a"][2], length, t["blocks"][ident][start+n]), (n, n+1, 37))
        rows = reference(program(), suite)
        self.assertNotEqual(rows[0]["blocks"], rows[1]["blocks"])
        self.assertNotEqual(rows[0]["blocks"][1][2], rows[3]["blocks"][1][2])
        trace = [dict(r, marks=1, path=p) for r, p in zip(rows, [2, 1, 2, 2] * 2)]
        compare(rows, trace, True, True)
        for bad in [dict(path=1), dict(path=2), dict(marks=2), dict(marks=0), dict(path=3)]:
            with self.subTest(bad=bad), self.assertRaises(CheckError):
                compare(rows, trace[:4] + [dict(r, **bad) for r in trace[4:]], True, True)
        with self.assertRaises(CheckError):
            compare(rows, trace, False, False)

    def test_recognition_response(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            tree = root / "tree.json"
            tree.write_text("{}")

            def reply(command, payload, stderr):
                msg = json.loads(payload)
                self.assertEqual(set(msg), {"version", "stage", "input", "entry", "output_dir"})
                self.assertEqual((msg["version"], msg["stage"]), (3, "recognize"))
                (Path(msg["output_dir"]) / "ir.mlir").write_text("module {}")
                stderr.touch()
                return json.dumps(dict(artifact="ir.mlir", decision=decision, reason=why))

            for i, (decision, why) in enumerate([("ordered", "extra effect"), ("none", "x"), ("candidate", "")]):
                with patch("native.run", side_effect=reply):
                    args = (["demo"], "recognize", "sweep", tree, root / str(i))
                    if i == 0:
                        self.assertEqual(request(*args, version=3)[1:], (decision, why))
                    else:
                        with self.assertRaises(CheckError):
                            request(*args, version=3)


if __name__ == "__main__":
    unittest.main()
