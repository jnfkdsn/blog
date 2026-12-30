"""Check exact observations before and after lowering. Run from minitensor/."""
import argparse
from math import inf, nan
from pathlib import Path
from subprocess import run
from tempfile import TemporaryDirectory
import unittest

import mt
from practice.observe import check
from reference.scalar import compare, shapes
from tensors import cases, center

tool = None


def trace(fn, *dims):
    return mt.trace(mt.function(fn), [mt.TensorSpec(s) for s in dims])


class Tensors(unittest.TestCase):
    def trials(self, source, rows):
        # Return a tuple even for one result, so scalar/vector observations stay distinct.
        graph = source.program.graph
        def compare_values(got, want):
            compare(graph, list(got), list(want))
        with TemporaryDirectory() as tmp:
            native = mt.compile(source, output=Path(tmp)/"lib", tool=tool) if tool else None
            for args, want in rows:
                compare_values(source.reference(*args), want)
                if native:
                    # Keep the public wrapper check, including the result schema.
                    compare_values(native(*args), want)
                    # The default 0xff bytes are already a NaN. Check that the
                    # native call also replaces two different finite contents.
                    library = native.library
                    inputs = library.bind(args)
                    for fill in (-12., 19.):
                        outputs = library.invoke(inputs, prefill=fill)
                        compare_values([out.read() for out in outputs], want)

    def test_three_programs(self):
        for fn, sizes, args, expected in cases.values():
            with self.subTest(name=fn.body.__name__):
                self.trials(mt.trace(fn, [mt.TensorSpec(s) for s in sizes]), [(args, expected)])

    def test_bias_decomposition(self):
        def both(x, b):
            return mt.bias_add(x, b), x + mt.broadcast_in_dim(b, x.shape, [1])
        x = [[1., 3., -0.], [5., 9., -1.]]
        want = [[3., -1., -0.], [7., 5., -1.]]
        self.trials(trace(both, (2, 3), (3,)), [([x, [2., -4., -0.]], (want, want))])

    def test_axis_pair(self):
        def axes(x):
            mu = mt.reduce_sum(x, -1) / x.shape[-1]
            correct = x - mt.broadcast_in_dim(mu, x.shape, [0])
            return correct, x - mu, mt.reduce_max(x, 0, True), mt.reduce_sum(x, 0)
        self.trials(trace(axes, (2, 2)), [
            ([[[1, 3], [5, 9]]], ([[-1, 1], [-2, 2]], [[-1, -4], [3, 2]], [[5, 9]], [6, 12])),
            ([[[1, 3], [4, 0]]], ([[-1, 1], [2, -2]], [[-1, 1], [2, -2]], [[4, 3]], [5, 3])),
        ])
        with self.assertRaisesRegex(ValueError, "broadcast"):
            trace(axes, (2, 3))

    def test_singletons(self):
        for shape, x, result in [
                ((2, 1), [[2], [4]], ([[0], [0]], [[2], [4]])),
                ((1, 3), [[3, 2, 4]], ([[0, -1, 1]], [[3]]))]:
            self.trials(mt.trace(center, [mt.TensorSpec(shape)]), [([x], result)])
        self.trials(trace(lambda x, y: (x + y, x * y), (2, 1), (3,)), [
            ([[[2], [3]], [1, 2, 3]], ([[3, 4, 5], [4, 5, 6]], [[2, 4, 6], [3, 6, 9]]))])

    def test_order_and_zeros(self):
        def summarize(x):
            return mt.reduce_sum(x, 0), mt.reduce_max(x, -1), mt.reduce_max(x, 0, True)
        self.trials(trace(summarize, (3,)), [
            ([[2**24, 1, -(2**24)]], (0., 2**24, [2**24])),
            ([[2**24, -(2**24), 1]], (1., 2**24, [2**24])),
            ([[-0., -0., -0.]], (0., -0., [-0.])),
            ([[0., -0., -0.]], (0., 0., [0.])),
            ([[-0., -0., 0.]], (0., 0., [0.])),
            ([[-3., -2., -5.]], (-10., -2., [-2.])),
            ([[nan, 1., inf]], (nan, nan, [nan])),
            ([[1., inf, nan]], (nan, nan, [nan])),
            ([[inf, -inf, 1.]], (nan, inf, [inf])),
        ])
        self.trials(trace(summarize, (1,)), [([[-0.]], (0., -0., [-0.]))])

    def test_scalar_and_vector(self):
        def scalars(x, y):
            return mt.relu(x), mt.reshape(x, [1]), mt.reshape(y, ()), 1 / x, 3 - x, 2 * x + 1
        self.trials(trace(scalars, (), (1,)), [
            ([-0., [2.]], (-0., [-0.], 2., -inf, 3., 1.)),
            ([2., [1.]], (2., [2.], 1., .5, 1., 5.)),
        ])
        def quotients(x, y):
            return (x/y,)
        self.trials(trace(quotients, (7,), (7,)), [
            ([[1., -1., 0., 1., inf, 2.**-149, 2.**127], [0., -0., 0., -inf, inf, 2., .25]],
             ([inf, inf, nan, -0., nan, 0., inf],))])

    def test_dense_and_order(self):
        def frozen():
            x = mt.constant([[0., -0.], [nan, inf]])
            return x, mt.constant([2, 2]), mt.reshape(mt.constant(-0.), (1, 1))
        self.trials(trace(frozen), [([], ([[0., -0.], [nan, inf]], [2., 2.], [[-0.]]))])
        self.trials(trace(lambda x: (mt.reshape(x, (3, 2)),), (2, 3)), [
            ([[[0, 1, 2], [3, 4, 5]]], ([[0, 1], [2, 3], [4, 5]],))])

    def test_host_literal_rounding(self):
        # Python integer -> binary64 -> binary32, for both frozen and runtime inputs.
        x = 2**53 + 2**29 + 1
        src = trace(lambda arg: (arg, mt.constant(x)), ())
        self.assertEqual(src.program.graph["steps"][0]["bits"], [0x5A000000])
        self.trials(src, [([x], (2.**53, 2.**53))])

    def test_reject_dsl(self):
        for f in [lambda x: mt.reduce_max(x, -3), lambda x: mt.reduce_sum(x, True),
                  lambda x: mt.reduce_sum(x, 1, 1), lambda x: mt.broadcast_in_dim(x, (2, 2), (1, 0)),
                  lambda x: mt.broadcast_in_dim(x, (2, 2), (0, 0)),
                  lambda x: mt.reshape(x, [5]), lambda x: mt.reshape(x, [-1]),
                  lambda x: mt.constant([[1], [1, 2]]), lambda x: mt.constant([])]:
            with self.subTest(f=f), self.assertRaises(ValueError):
                trace(f, (2, 2))
        with self.assertRaises(ValueError):
            trace(lambda x: mt.reduce_max(x, 0), ())
        with self.assertRaises(ValueError):
            trace(mt.transpose, (1,))
        with self.assertRaises(TypeError):
            mt.constant(3.)
        g = trace(lambda x: mt.reduce_max(x, 0), (1,)).program.graph
        g["steps"][0]["axis"] = -1
        with self.assertRaises(ValueError):
            shapes(g)

    def test_verify_files(self):
        if not tool:
            self.skipTest("use --tool")
        for name, params, call, reason in [
            ("add", ["2x2x", "2x"], "(%0, %1) -> 2x2x", "equal shapes"),
            ("broadcast_in_dim", ["2x"], "(%0) {dims = array<i64: 1>} -> 2x3x", "extent"),
            ("broadcast_in_dim", ["2x2x"], "(%0) {dims = array<i64: 1,0>} -> 2x2x", "increasing"),
            ("reduce_sum", ["2x2x"], "(%0) {axis = -1 : i64, keepdims = false} -> 2x", "axis"),
            ("reduce_max", ["2x2x"], "(%0) {axis = 0 : i64, keepdims = true} -> 2x", "inferred"),
            ("reshape", ["2x2x"], "(%0) -> 5x", "element count"),
            ("transpose", ["2x3x"], "(%0) -> 2x3x", "inferred"),
            ("constant", [], "() {value = dense<1.0> : tensor<f32>} -> 1x", "dense f32"),
            ("reduce_sum", ["2x"], "(%0) {axis = 0 : i64, keepdims = false, extra = true} -> ", "outside")]:
            with self.subTest(name=name):
                args, ret = call.split(" -> ")
                types = [f"tensor<{p}f32>" for p in params]
                result = f"tensor<{ret}f32>"
                decl = ", ".join(f"%{i}: {t}" for i,t in enumerate(types))
                src = (f"func.func @entry({decl}) -> {result} {{\n"
                       f'  %z = "mt.{name}"{args} : ({", ".join(types)}) -> {result}\n'
                       f"  return %z : {result}\n}}\n")
                job = run([tool, "lower", "-"], text=True, input=src, capture_output=True)
                self.assertEqual(job.returncode, 1, job.stderr)
                self.assertIn(reason, job.stderr)
                self.assertFalse(job.stdout)

    def test_abi_and_oracle(self):
        if not tool:
            self.skipTest("use --tool")
        from runtime.host import Buffer, descriptors
        src = trace(lambda x: x + 1, ())
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "scalar"
            fn = mt.compile(src, output=path, tool=tool)
            self.assertEqual(check(path/"model.so", [[2.], [3.]], lambda x: [x+1], self.assertEqual), 2)
            out = Buffer([], 9.)
            for shape in ([1], []):
                buf = Buffer(shape, [2.] if shape else 2.)
                srcs = descriptors([buf])
                if not shape:
                    srcs[0].bytes = 3
                code = fn.library.run(srcs, 1, descriptors([out]), 1)
                self.assertEqual(code, 3 if shape else 5)
                self.assertEqual(out.read(), 9.)
            with self.assertRaises(ValueError):
                mt.attach(trace(lambda x: x + 2, ()), path/"model.so")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tool", type=Path)
    tool = parser.parse_args().tool
    unittest.main(argv=["test_tensors"], verbosity=2)
