"""Fast construction tests, then optional real imports and native calls (never a mock)."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import mt
from demo_frontends import DATA, ROOT, SPECS, forward, last, named_block, ordinary

# Standard unittest discovery runs the dependency-free subset.
opts = argparse.Namespace(tool=None, torch=False)


class Syntax(unittest.TestCase):
    def test_independent_file(self):
        s = mt.trace(forward, SPECS)
        self.assertEqual(s.program.graph, json.loads((ROOT / "results/pair/graph.json").read_text()))
        self.assertIn('loc("demo_frontends.py:', s.program.mlir)
        self.assertEqual(s.reference(*DATA)[0], [[3, -16], [7, 2]])

    def test_static_build(self):
        events = []

        @mt.function
        def make(x, w, b):
            events.append(x.shape)
            z = x @ w
            for i in range(2):
                z = z + b
            return {"left": z, "right": z}

        s = mt.trace(make, SPECS)
        out = s.reference(*DATA)
        out["left"][0][0] = 77
        self.assertEqual(out["right"][0][0], 5)
        self.assertEqual(s.reference(*DATA)["left"][0][0], 5)
        self.assertEqual(events, [(2, 3)])

    def test_no_data(self):
        for op in (lambda x: x if x else x, lambda x: x[0],
                   lambda x: x.item(), lambda x: x == x):
            with self.subTest(op=op), self.assertRaisesRegex(TypeError, "test_frontends.py"):
                mt.trace(mt.function(op), SPECS[:1])
        with self.assertRaisesRegex(ValueError, "mt.bias_add"):
            mt.trace(forward, SPECS[:2] + [mt.TensorSpec((1,))])
        with self.assertRaisesRegex(ValueError, "mt.matmul"):
            mt.trace(forward, [SPECS[0], SPECS[0], SPECS[2]])
        with self.assertRaises(ValueError):
            mt.TensorSpec((True, 2))

    def test_no_leaks(self):
        seen = []

        @mt.function
        def escape(x):
            seen.append(x)
            return mt.relu(seen[0])

        mt.trace(escape, SPECS[:1])
        with self.assertRaisesRegex(TypeError, "active graph"):
            mt.trace(escape, SPECS[:1])

    def test_native_dsl(self):
        if not opts.tool:
            self.skipTest("use --tool for compiled calls")

        @mt.function
        def twice(x):
            return x, x

        with TemporaryDirectory() as tmp:
            fn = mt.compile(twice, inputs=SPECS[:1], tool=opts.tool, output=Path(tmp)/"copy")
            l, r = fn(DATA[0])
            l[0][0] = 9
            self.assertEqual(r, DATA[0])
            self.assertEqual(r[0][0], 1)


class Imports(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not opts.torch:
            raise unittest.SkipTest("use --torch for export tests")
        global torch
        import torch
        torch.set_num_threads(1)
        cls.x = torch.tensor(DATA[0], dtype=torch.float32)

    def export(self, body, *args, **kwargs):
        class Model(torch.nn.Module):
            def forward(self, *xs):
                return body(*xs)
        mod = body if isinstance(body, torch.nn.Module) else Model()
        return torch.export.export(mod, args or (self.x.clone(),), strict=True, **kwargs)

    def take(self, ep):
        return mt.from_export(ep, numerics="ordered_f32")

    def test_consent_and_call(self):
        ep = self.export(named_block(torch, "tuple"))
        with self.assertRaisesRegex(ValueError, "ordered_f32"):
            mt.from_export(ep, numerics="exact_torch")
        s = self.take(ep)
        for bad in (self.x[:1], self.x.double(), self.x.t().contiguous().t(),
                    self.x.clone().requires_grad_(), self.x[0].expand(2, 3)):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                s.reference(bad)
        with self.assertRaisesRegex(ValueError, "positional"):
            s.reference()
        ep.state_dict["weight"] = torch.zeros(2, 3)
        with self.assertRaisesRegex(ValueError, "p_weight"):
            s.reference(self.x)

    def test_signatures(self):
        pair, mapping, reverse = (self.take(self.export(named_block(torch, v)))
                                  for v in ("tuple", "dict", "reverse"))
        self.assertEqual(pair.program.graph, mapping.program.graph)
        self.assertEqual(mapping.program.result.keys, ("pre", "post"))
        self.assertEqual([s.source for s in mapping.program.inputs], [0, "weight", "bias"])
        self.assertEqual(reverse.program.returns, (5, 3))
        direct, one = (self.take(self.export(f)) for f in
                       (lambda x: torch.relu(x), lambda x: (torch.relu(x),)))
        self.assertEqual(direct.program.graph, one.program.graph)
        self.assertIs(type(one.reference(self.x)), tuple)
        self.assertIs(type(direct.reference(self.x)), torch.Tensor)

    def test_binding_alignment(self):
        s = self.take(self.export(named_block(torch, "dict")))
        x = torch.frombuffer(bytearray(25), offset=1, dtype=torch.float32).view(2, 3)
        self.assertTrue(x.is_contiguous())
        with self.assertRaisesRegex(ValueError, "slot 0 / x: expected an aligned"):
            s.reference(x)
        offset = torch.zeros(7)[1:].view(2, 3).copy_(self.x)
        self.assertTrue(torch.equal(s.reference(offset)["post"], s.reference(self.x)["post"]))

    def test_writable_results(self):
        s = self.take(self.export(named_block(torch, "dict")))
        with TemporaryDirectory() as tmp:
            calls = [s.reference]
            if opts.tool:
                calls.append(mt.compile(s, tool=opts.tool, output=Path(tmp)/"write"))
            for call in calls:
                with torch.inference_mode():
                    out = call(self.x)
                out["pre"].zero_()
                self.assertEqual(out["post"].tolist(), [[4, 0], [8, 4]])
                out["post"].fill_(8)
                self.assertEqual(out["pre"].tolist(), [[0, 0], [0, 0]])

    def test_shape_and_structure(self):
        dynamic = self.export(named_block(torch, "tuple"),
                              dynamic_shapes=({0: torch.export.Dim("m", max=8)},))
        for ep, error in [
                (dynamic, "dynamic"),
                (self.export(lambda x: (x,)), "aliases an input"),
                (self.export(lambda x: (torch.relu(x), (torch.relu(x),))), "nested"),
                (self.export(lambda x: (lambda y: (y, y))(torch.relu(x))), "repeated"),
                (self.export(lambda x: torch.relu(x).view(3, 2)), "view"),
                (self.export(lambda x: torch.relu(x).clone()), "clone"),
                (self.export(lambda x: x.relu_()), "relu_"),
                (self.export(lambda x: x.relu_()).run_decompositions({}), "USER_INPUT_MUTATION"),
                (self.export(lambda x: torch.relu(x), self.x.double()), "f32")]:
            with self.subTest(error=error), self.assertRaisesRegex(ValueError, error):
                self.take(ep)

    def test_state_effect(self):
        class Stateful(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.register_buffer("bias", torch.ones(3))

            def forward(self, x):
                return x + self.bias.add_(1)
        ep = self.export(Stateful())
        with self.assertRaisesRegex(ValueError, "add_"):
            self.take(ep)
        with self.assertRaisesRegex(ValueError, "BUFFER_MUTATION"):
            self.take(ep.run_decompositions({}))

    def test_arity_and_overloads(self):
        with self.assertRaisesRegex(ValueError, "operands"):
            self.take(self.export(lambda x: x + 1))
        for f, y, error in [
                (lambda x, b: torch.add(x, b, alpha=2), torch.ones(3), "alpha"),
                (lambda x, b: x + b, torch.ones(1), "mt.bias_add"),
                (lambda x, b: x + b, torch.ones(2, 1), "mt.bias_add"),
                (lambda x, b: b + x, torch.ones(3), "mt.bias_add"),
                (lambda x, b: x @ b, torch.ones(3), "mt.matmul"),
                (lambda x, b: torch.nn.functional.linear(x, b), torch.ones(2, 3), "operands")]:
            with self.subTest(error=error), self.assertRaisesRegex(ValueError, error):
                self.take(self.export(f, self.x, y))
        ep = self.export(ordinary(torch)).run_decompositions()
        with self.assertRaisesRegex(ValueError, "permute"):
            self.take(ep)
        s = self.take(self.export(lambda x, w, b: torch.relu(x @ w + b),
                                  self.x, torch.ones(3, 2), torch.ones(2)))
        self.assertEqual(s.program.graph, mt.trace(last, SPECS).program.graph)

    def test_residual(self):
        from tensors import cases
        def block(x, w0, b0, w1, b1):
            h = torch.relu(x @ w0 + b0)
            p, q = h @ w1, torch.relu(h + b1)
            return p, q, p + q
        args = [torch.tensor(x, dtype=torch.float32) for x in cases["branches"][2]]
        ep = self.export(block, *args)
        src = self.take(ep)
        self.assertEqual(src.program.graph["steps"][-1]["op"], "mt.add")
        with TemporaryDirectory() as tmp:
            native = mt.compile(src, tool=opts.tool, output=Path(tmp)/"residual") if opts.tool else None
            for x in (args[0], 2 * args[0]):
                batch = [x, *args[1:]]
                want = block(*batch)
                for fn in [ep.module(), src.reference] + ([native] if native else []):
                    torch.testing.assert_close(fn(*batch), want, rtol=0, atol=0)

    def test_prepare(self):
        for k, n in [(3, 2), (3, 1), (1, 3), (1, 1), (3, 3)]:
            x = torch.ones(2, k)
            ep = self.export(ordinary(torch, k, n), x)
            ep.state_dict["0.weight"].copy_(torch.arange(k*n).reshape(n, k))
            ep.state_dict["0.bias"].fill_(1)
            s = self.take(ep)
            self.assertTrue(torch.equal(s.reference(x), ep.module()(x)))
            record, = s.adapter.preparations
            self.assertEqual(record["shared"], min(k, n) == 1)
            self.assertEqual(record["copied_bytes"], 0 if record["shared"] else 4*k*n)

    def test_real_calls(self):
        if not opts.tool:
            self.skipTest("use --tool for compiled calls")
        with TemporaryDirectory() as tmp:
            for k, n in [(3, 2), (3, 1), (1, 3), (3, 3)]:
                x = torch.arange(2*k, dtype=torch.float32).reshape(2, k)
                ep = self.export(ordinary(torch, k, n), x)
                w = ep.state_dict["0.weight"]
                w.copy_(torch.arange(k*n).reshape(n, k))
                ep.state_dict["0.bias"].fill_(1)
                s = self.take(ep)
                fn = mt.compile(s, tool=opts.tool, output=Path(tmp)/f"l{k}x{n}")
                y = fn(x)
                frozen = y.clone()
                self.assertTrue(torch.equal(y, ep.module()(x)))
                w.add_(2)
                updated = fn(x)
                self.assertTrue(torch.equal(updated, ep.module()(x)))
                self.assertTrue(torch.equal(updated, s.reference(x)))
                updated.zero_()
                self.assertTrue(torch.equal(y, frozen))
            fn = mt.compile(forward, inputs=SPECS, tool=opts.tool, output=Path(tmp)/"pair")
            reverse = self.take(self.export(named_block(torch, "reverse")))
            with self.assertRaisesRegex(ValueError, "return order"):
                mt.attach(reverse, Path(tmp)/"pair/model.so")
            self.assertEqual(fn(*DATA), fn.source.reference(*DATA))

    def test_rounding(self):
        if not opts.tool:
            self.skipTest("use --tool for compiled calls")
        e = 2.0**-13
        x, w = torch.zeros(4, 16), torch.zeros(16, 16)
        x[:, 0], x[:, 1] = 1., -(1.+e)
        w[0], w[1] = 1., 1.-e
        ep = self.export(lambda a, b: torch.mm(a, b), x, w)
        src = self.take(ep)
        with TemporaryDirectory() as tmp:
            fn = mt.compile(src, tool=opts.tool, output=Path(tmp)/"dot")
            values = fn(x, w)
            self.assertTrue(torch.equal(values.view(torch.int32), src.reference(x, w).view(torch.int32)))
            self.assertEqual(torch.count_nonzero(values.view(torch.int32)).item(), 0)
            print("mm sample", "torch", ep.module()(x, w)[0, 0].item(), "MT", values[0, 0].item())


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--tool", type=Path)
    cli.add_argument("--torch", action="store_true")
    opts = cli.parse_args()
    unittest.main(argv=["test_frontends"], verbosity=2)
