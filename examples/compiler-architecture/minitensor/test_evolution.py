"""Nearby graphs that must not silently turn into the demonstration."""
import argparse
from math import copysign, inf, isnan
from pathlib import Path
from subprocess import run
from tempfile import TemporaryDirectory
import unittest

import mt
from evolution import native, trace
from reference.native import check_writes
from runtime.host import Model

tool = None


@mt.function
def inverse(x):
    return mt.rsqrt(x)


class Semantics(unittest.TestCase):
    data = [[-0., 0., -4., -inf, inf, float("nan"), 6., 1e-41]]

    def test_missing_store(self):
        class NoStore(Model):
            def __init__(self):
                self.inputs = self.outputs = [[1]]

            def run(self, *unused):
                return 0  # Report success without touching the output.

        model = NoStore()
        self.assertTrue(isnan(model.invoke(model.bind([[-4.]]))[0].read()[0]))
        # The second case would pass a single check with a seed of -12.
        for op, value in [(inverse, -4.), (mt.function(lambda x: x), -12.)]:
            graph = trace(op, (1,)).program.graph
            with self.assertRaisesRegex(AssertionError, "output 0"):
                check_writes(model, graph, [[value]])

    def test_special(self):
        inv = trace(inverse,(8,))
        out = inv.reference(*self.data)
        self.assertEqual(out[:2],[-inf,inf])
        self.assertTrue(isnan(out[2]) and isnan(out[3]) and isnan(out[5]))
        self.assertEqual((out[4],copysign(1.,out[4])),(0.,1.))
        with self.assertRaises(ValueError):
            trace(mt.function(lambda x:mt.rsqrt(x)),(0,))

    def test_native(self):
        if not tool:
            self.skipTest("supply --tool")
        with TemporaryDirectory() as tmp:
            dest = Path(tmp)
            inv = trace(inverse,(8,))
            native(inv,[self.data],dest/"special",tool,False)
            bad = dest/"wrong.mlir"
            bad.write_text('''module {
  func.func @entry(%x: tensor<8xf32>) -> tensor<1xf32> {
    %v = "mt.rsqrt"(%x) : (tensor<8xf32>) -> tensor<1xf32>
    return %v : tensor<1xf32>
  }
}''')
            p = run([tool,"verify",bad],capture_output=True,text=True)
            self.assertTrue(p.returncode and "inferred" in p.stderr and "tensor<8xf32>" in p.stderr,p.stderr)

    def test_region(self):
        if not tool:
            self.skipTest("supply --tool")
        def candidate(case):
            @mt.function
            def graph(x,g,d,e):
                sq = x * (g if case=="other" else x)
                total = mt.reduce_sum(sq,axis=int(case!="axis"),keepdims=True)
                s = mt.rsqrt(total/d + e)
                y = (x*s) * g
                return {"sum":(total,y),"reuse":(y,s+1),"duplicate":(s,y,s)}.get(case,y)
            return trace(graph,(2,2),(2,),(),())
        args = ([[1.,-3.],[2.,5.]],[1.5,-2.],7.,.25)
        with TemporaryDirectory() as tmp:
            for case in ("sum","reuse","duplicate","other","axis","dynamic"):
                native(candidate(case), [args],Path(tmp)/case,tool,case in ("duplicate","dynamic"))


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--tool",type=Path)
    tool = cli.parse_args().tool
    if not __debug__:
        cli.error("run without -O")
    unittest.main(argv=["test_evolution"],verbosity=2)
