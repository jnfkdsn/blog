"""Native checks for the optimizer, including the descriptor budget."""
import argparse
import json
from pathlib import Path
from subprocess import run
from tempfile import TemporaryDirectory
import unittest

import mt
from reference.scalar import compare, interpret
from schedules import layer

tool = None


class Schedules(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if tool is None:
            raise unittest.SkipTest("specify --tool for native scheduling tests")

    def build(self, body, sizes, policy="auto"):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name) / "result"
        entry = mt.compile(mt.function(body), inputs=[mt.TensorSpec(s) for s in sizes],
                           tool=tool, output=root, opt=policy)
        plan = json.loads((root / "schedule.json").read_text())
        ir = (root / "loops.mlir").read_text()
        return entry, plan, ir

    def check(self, entry, *args):
        model = entry.library
        values = model.bind(args)
        snapshot = [bytes(v.data) for v in values]
        expected = interpret(model.graph, args)
        # Unwritten 0xff is a NaN. Both initial contents must be overwritten,
        # even when one coincides with the expected value.
        for fill in (-12., 19.):
            out = model.invoke(values, prefill=fill)
            compare(model.graph, [v.read() for v in out], expected)
            self.assertEqual(snapshot, [bytes(v.data) for v in values])
        return out

    def test_tails_and_precision(self):
        for width in (1, 2, 3, 4, 5, 6, 7, 8, 9):
            for policy in ("tile", "pack"):
                n = width
                entry, plan, ir = self.build(layer.body, [(1, 3), (3, n), (n,)], policy)
                mode = plan["regions"][0]["schedule"]
                self.assertEqual(mode, ("tile4" if n >= 4 else "scalar") if policy == "tile"
                                 else ("pack" if n > 1 else "scalar"))
                if mode == "tile4":
                    self.assertEqual(ir.count("arith.mulf"), 1 + 4 if n % 4 else 4)
                    self.assertIn("iter_args", ir)
                # Initializing the reduction with bias loses 1. Contracting
                # the second product with its addition leaves a positive residue.
                self.check(entry, [[2**24, -2**24, 0]], [[1]*n]*3, [1]*n)
                e = 2**-13
                self.check(entry, [[1, -(1+e), 0]], [[1]*n, [1-e]*n, [0]*n], [0]*n)
                self.check(entry, [[1, 0, -1]], [list(range(n)), [-1]*n, [1]*n], [2]*n)
                self.check(entry, [[float("inf"), -1, 1]], [[0]*n]*3, [0]*n)

    def test_prepacked(self):
        def fused(x, p, b):
            return mt.relu(mt.bias_add(x @ mt.transpose(p), b))

        def exposed(x, p, b):
            w = mt.transpose(p)
            return mt.relu(mt.bias_add(x @ w, b)), w

        for body, folded in ((fused, True), (exposed, False)):
            fn, plan, _ = self.build(body, [(2,3), (5,3), (5,)])
            self.assertEqual(plan["facts"][0]["state"], "index" if folded else "stored")
            self.assertEqual(plan["regions"][-1]["schedule"] == "prepacked", folded)
            self.check(fn, [[1,-1,.1], [2,4,-5]], [[i,-1,2] for i in range(5)], [1]*5)

    def test_edges(self):
        def graph(x, w, b):
            c = x @ w
            z = mt.bias_add(c, b)
            unused = mt.relu(z)
            return mt.relu(z), c + c, c
        entry, plan, _ = self.build(graph, [(1, 2), (2, 2), (2,)])
        self.assertEqual(plan["facts"][0], dict(value=3, live_reads=3, returns=1, state="stored"))
        self.assertEqual(plan["facts"][2]["state"], "dead")
        self.assertEqual(plan["matches"][0]["choice"], "post: product has another use")
        self.check(entry, [[1, 2]], [[-2, -3], [3, 1]], [1, -1])

    def test_return_bias_and_duplicates(self):
        def graph(a, w, b):
            z = mt.bias_add(a @ w, b)
            y = mt.relu(z)
            return y, z, y
        entry, plan, _ = self.build(graph, [(1, 2), (2, 2), (2,)])
        self.assertIn("bias has another use", plan["matches"][0]["choice"])
        a, b, c = self.check(entry, [[1, -1]], [[1, 2], [3, 4]], [-1, 3])
        a.data[0] = 123
        self.assertEqual((b.data[0], c.data[0]), (-3, 0))

    def test_no_scratch(self):
        def graph(x):
            unused = mt.relu(x)
            return x, x
        entry, plan, _ = self.build(graph, [()])
        self.assertEqual(plan["scratch"], [])
        a, b = self.check(entry, -0.)
        a.data[0] = 1
        self.assertEqual(b.data[0], 0.)

    def test_axes(self):
        def graph(x, v):
            left = mt.broadcast_in_dim(v, x.shape, (0,))
            right = mt.broadcast_in_dim(v, x.shape, (1,))
            return left - x, x / right, right
        entry, plan, _ = self.build(graph, [(2, 2), (2,)])
        self.assertEqual([f["state"] for f in plan["facts"][:2]], ["index", "stored"])
        self.check(entry, [[1, -1], [-0., 0]], [1, 2])

    def test_rows(self):
        def quotient(x, a):
            return mt.reduce_sum(x, 1, True) / a
        def both(x, a):
            q = quotient(x, a)
            return q, x - q, q
        def one(x, a):
            return x - quotient(x, a)
        def shared(x, a):
            q = quotient(x, a)
            return x - q, mt.relu(q)
        def column(x, a):
            return x - mt.reduce_sum(x, 0, True) / a
        for body in (both, one, shared, column):
            for m, n in [(2, 3), (1, 3), (3, 1), (2, 2)]:
                entry, plan, ir = self.build(body, [(m,n), ()])
                rows = [r for r in plan["regions"] if "row_div" in r]
                self.assertEqual(bool(rows), body in (both, one) and n > 1)
                if rows:
                    self.assertEqual(rows[0]["emit_rows"], body == both)
                    self.assertEqual(ir.count("arith.divf"), 1)
                x = [[2**24, -2**24, i+1][:n] for i in range(m)]
                for a in (2., -0., 7.):
                    self.check(entry, x, a)

    def test_budget(self):
        t = "tensor<2x2xf32>"
        src = [f"func.func @entry(%a: {t}, %w: {t}) -> {t} {{"]
        src += [f'%c = "mt.matmul"(%a, %w) : ({t}, {t}) -> {t}']
        last = "%c"
        for i in range(124):
            src += [f'%r{i} = "mt.relu"({last}) : ({t}) -> {t}']
            last = f"%r{i}"
        src += [f"return {last} : {t}", "}"]
        with TemporaryDirectory() as path:
            f = Path(path) / "full.mlir"
            report = Path(path) / "plan.json"
            f.write_text("\n".join(src))
            run([tool, "schedule", f, "pack", report], capture_output=True, check=True)
            info = json.loads(report.read_text())["regions"][0]
            self.assertEqual(info["pack_reject"], "descriptor limit")
            self.assertEqual(info["schedule"], "scalar")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tool", type=Path, required=True)
    tool = parser.parse_args().tool
    unittest.main(argv=[__file__])
