"""Test the observation tools, source contracts and independent controls."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from array_host import collect, compare
from arrays import arguments, select
from evolve import CHANGES, regressions
from frontend import HERE, Invalid, MAX, Unsupported, bind
from native import CheckError, request
from schedule import boundary_report, boundary_suite, verify_groups
from unroll import VALUES
from views import reference, trials


def changed(case):
    path = CHANGES[case]
    return bind(path.read_text(), path.name, changes=True)


class Scheduling(unittest.TestCase):
    def test_groups_from_control(self):
        record = json.loads((HERE / "arrays/groups.json").read_text())
        self.assertEqual(record["values"], VALUES)
        self.assertEqual(len(record["rows"]), 13)
        for n, row in enumerate(record["rows"]):
            self.assertEqual(row["n"], n)
            self.assertEqual(row["result"], max([record["seed"]] + VALUES[:n]))
            groups = row["groups"]
            self.assertEqual([s for i, s in groups], [4] * (n // 4) + [1] * (n % 4))
            self.assertEqual([j for i, s in groups for j in range(i, i+s)], list(range(n)))

    def test_same_data_different_offsets(self):
        for b in (2, 3, 8, 17, 256):
            suite = boundary_suite(b, 2)
            cases = {t["name"]: t for t in suite}
            self.assertEqual(len(cases), len(suite))
            for n in (0, 1, b-1, b, b+1, 2*b+1):
                for key in ("a", "b"):
                    def window(start):
                        t = cases[f"n{n}-offset{start}"]
                        j, origin, size = t[key]
                        self.assertEqual(origin, start)
                        return t["blocks"][j][start:start+size]
                    self.assertEqual(window(0), window(1))
        for w, k in ((1, 2), (257, 2), (8, 1), (8, 129)):
            with self.assertRaises(CheckError):
                boundary_suite(w, k)

    def test_probe_rows(self):
        empty = dict(blocks=[[]], name="empty", seed=-177, call=1, status=0, slot=0, events=[])
        data = "chunk 0 4\nchunk 4 1\n0 0 1 2 0\n0 0 1 1 0\n"
        rows = collect(data, [empty, empty], True)
        self.assertEqual([r["chunks"] for r in rows], [[[0, 4], [4, 1]], []])
        for line in ("chunk 2\n", "chunk 2 3\n", "chunk 2 z\n", "0 0 1 2 0\n"):
            with self.assertRaises(CheckError):
                collect(data+line, [empty, empty], True)
        with self.assertRaises(CheckError):
            collect(data, [empty, empty], False)
        with self.assertRaises(CheckError):
            compare([empty, empty], rows[:1], True, False)

    def test_long_boundaries_above_a_short_input_cutoff(self):
        for b, k in ((2, 2), (4, 32), (8, 32), (17, 5)):
            suite = boundary_suite(b, k)
            rows = []
            for seed in (-177, 503):
                for t in suite:
                    n = t["n"]
                    path = 2 if n >= 64 and t["name"] != "overlap" else 1
                    chunks = [[i, min(b, n-i)] for i in range(0, n, b)] if path == 2 else []
                    rows.append(dict(name=t["name"], seed=seed, status=0, path=path, chunks=chunks))
            with TemporaryDirectory() as tmp:
                report = Path(tmp) / "boundaries.tsv"
                before = [dict(r, path=1) for r in rows]
                counts = boundary_report(suite, before, rows, b, k, report)
                lines = [line.split("\t") for line in report.read_text().splitlines()[1:]]
                self.assertEqual(len(lines), 18)
                for n in (k*b-1, k*b, k*b+1):
                    names = {row[1] for row in lines if int(row[0]) == n}
                    wide = "wide" if n == k*b+1 else f"n{n}-wide"
                    self.assertEqual(names, {wide, f"n{n}-offset0", f"n{n}-offset1"})
                    self.assertEqual(counts[n], [0, 0, 6] if n >= 64 else [6, 0, 0])
                for size, _, _, old, new, full in lines:
                    n = int(size)
                    self.assertEqual((old, new, int(full)),
                                     ("1", "2", n//b) if n >= 64 else ("1", "1", 0))

    def test_partial_only_and_missing_last_group(self):
        suite = boundary_suite(4, 32)
        singletons = dict(name="n127-wide", seed=503, status=0, path=2,
                          chunks=[[i, 1] for i in range(127)])
        whole = dict(singletons, name="wide", chunks=[[i, min(4, 129-i)] for i in range(0, 129, 4)])
        exact = dict(whole, name="n128-wide", chunks=whole["chunks"][:-1])
        rows = [singletons, exact, whole]
        verify_groups(suite, rows, 4)
        with TemporaryDirectory() as tmp:
            counts = boundary_report(suite, rows, rows, 4, 32, Path(tmp)/"trace")
            self.assertEqual(counts, {127: [0, 1, 0], 128: [0, 0, 1], 129: [0, 0, 1]})
        for row in (singletons, exact):
            with self.assertRaisesRegex(CheckError, row["name"]):
                verify_groups(suite, [dict(row, chunks=row["chunks"][:-1])], 4)

    def test_missing_overlap_and_oversize(self):
        suite = boundary_suite(4, 2)
        def check(chunks, **extra):
            row = dict(name="wide", status=0, path=2, chunks=chunks)
            verify_groups(suite, [dict(row, **extra)], 4)
        check([[4, 4], [0, 4], [8, 1]])
        check([[0, 1], [1, 4], [5, 4]])
        check([], path=1)
        check([], name="zero")
        for bad in ([], [[0, 4], [5, 4]], [[0, 4], [3, 4], [7, 2]],
                    [[0, 4], [4, 4], [8, 4]], [[0, 4], [4, 5]], [[0, 0], [0, 4], [4, 4], [8, 1]],
                    [[i, 1] for i in range(9)]):
            with self.subTest(bad=bad), self.assertRaises(CheckError):
                check(bad)
        with self.assertRaises(CheckError):
            check([[0, 4]], path=1)
        with self.assertRaises(CheckError):
            check([[0, 4], [4, 4], [8, 1]], status=2)

    def test_modes(self):
        with TemporaryDirectory() as tmp:
            tree = Path(tmp) / "tree.json"
            tree.write_text("{}")
            def response(command, payload, stderr):
                m = json.loads(payload)
                self.assertEqual(m["mode"], mode)
                self.assertNotIn("calls", m)
                self.assertEqual("width" in m, width is not None)
                if width:
                    self.assertEqual(m["width"], 5)
                dest = Path(m["output_dir"])
                (dest / "p.o").write_bytes(b"opaque")
                (dest / "p.mlir").write_text("module {}")
                return '{"artifact":"p.o","checkpoint":"p.mlir"}'
            for mode in ("dispatch", "trace", "scheduled", "scheduled-trace"):
                width = 5 if mode.startswith("scheduled") else None
                with patch("native.run", side_effect=response):
                    request(["driver"], "arrays", "sweep", tree, tree.parent/mode,
                            version=3, mode=mode, width=width)


class Evolution(unittest.TestCase):
    def test_old_frontend(self):
        for name, file in CHANGES.items():
            with self.subTest(name=name), self.assertRaises(Unsupported):
                bind(file.read_text(), file.name, views=True)
            self.assertEqual(changed(name).document["version"], 4)
        for name in ("step", "edge", "higher"):
            path = HERE / "checked" / (name + ".toy")
            tree = bind(path.read_text(), path.name, checked=True).document
            self.assertEqual(dict(tree, version=4), bind(path.read_text(), path.name, changes=True).document)

    def test_source_events(self):
        self.assertEqual(changed("gate").observe(0, MAX), (7, [7]))
        self.assertEqual(changed("gate").observe(1, MAX), ("overflow", [MAX]))
        self.assertEqual(changed("either").observe(0, MAX), ("overflow", [MAX]))
        self.assertEqual(changed("either").observe(1, MAX), (31, [31]))
        self.assertEqual(changed("guard").observe(0, MAX), (7, [MAX, 7]))
        self.assertEqual(changed("guard").observe(1, MAX), ("overflow", [MAX, MAX]))
        self.assertEqual(changed("guard").observe(0, 0), (31, [0, 0, 31]))

    def test_contract(self):
        gate = CHANGES["gate"].read_text()
        with self.assertRaises(Invalid):
            bind(gate.replace("c && bump(x) > 0", "false && x"), "bad", changes=True)
        with self.assertRaises(Unsupported):
            bind(gate + "\nfn f(z: i32) -> i32 { return z }", "many", changes=True)
        pair = CHANGES["pair"].read_text()
        with self.assertRaises(Unsupported):
            bind(pair.replace("return y + 1", "return first(y)"), "nested", changes=True)
        with self.assertRaises(Unsupported):
            bind(pair.replace("i < n", "true && i < n"), "mixed", changes=True)

    def test_store_before_second_failure(self):
        calls = [trials()[k] for k in ("full", "short-b")]
        def read(name):
            return reference(changed(name), calls, seeds=(503,))
        ok = read("pair")[0]
        self.assertEqual((ok["slot"], ok["blocks"][0][2:]), (2, [4, MAX]))
        failed = read("edgepair")[0]
        self.assertEqual((failed["status"], failed["slot"], failed["blocks"][0][2:]), (1, 503, [4, 0]))
        self.assertEqual([(r["status"], r["events"]) for r in read("marked")], [(1, [3, MAX]), (2, [3])])

    def test_cap_is_exercised_on_a_required_tensor_call(self):
        for n in (2, 3, 257):
            argv = ["evolve.py", "--case", "pair", "--object", "test.o", "--trace", "--length", str(n)]
            with patch("sys.argv", argv):
                suite, require = select(arguments(CHANGES), True)
            self.assertTrue(require)
            t = suite[3]
            self.assertEqual(t["name"], "changed")
            self.assertEqual(t["blocks"][0][1:3], [MAX, MAX-1])
            row, = reference(changed("pair"), [t], seeds=(-177,))
            self.assertEqual(row["status"], 0)
            self.assertEqual(row["blocks"][1][2:4], [MAX, MAX])
            self.assertEqual(row["blocks"][1][n+1:n+3], [MAX, 37])
            bad = dict(row, marks=1, path=2, blocks=[b.copy() for b in row["blocks"]])
            bad["blocks"][1][2] = -2147483647  # uncapped i32 addition of two
            with self.assertRaisesRegex(CheckError, "changed"):
                compare([row], [bad], True, False)

    def test_regression_scopes(self):
        scalar = list(regressions("scalar"))
        arrays = list(regressions("arrays"))
        self.assertEqual(len(scalar), 5)
        self.assertEqual(arrays[:len(scalar)], scalar)
        self.assertIn(("arrays.py", "compare", "renamed"), arrays)
        self.assertFalse(any(row[0] == "arrays.py" for row in scalar))


if __name__ == "__main__":
    unittest.main()
