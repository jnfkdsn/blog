"""Compare two trusted mt-opt binaries under the same current CPU driver."""
from argparse import ArgumentParser
from pathlib import Path
from subprocess import run
from tempfile import TemporaryDirectory
import json

import mt
from evolution import both, trace
from reference.scalar import compare, interpret
from test_targets import inputs, layer
from tensors import center


def compare_tools(previous,current):
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        for name,source,args in [
            ("linear",layer(8,3,5,"YC"),inputs(8,3,5)),
            ("center",trace(center,(2,3)),([[2.,5.,7.],[-1.,4.,2.]],))
        ]:
            expected = interpret(source.program.graph,args)
            plans = []
            for tag,tool in (("before",previous),("now",current)):
                out = root/tag/name
                mt.compile(source,output=out,tool=tool,opt="auto")
                model = mt.attach(source,out/"model.so")
                compare(source.program.graph,model(*args),expected)
                plans.append(json.loads((out/"schedule.json").read_text()))
            print(name,"outputs agree, same plan",plans[0]==plans[1])
        path = root/"norm.mlir"
        path.write_text(trace(both,(2,5),(5,)).program.mlir)
        for tag,tool in (("before",previous),("now",current)):
            test = run([tool,"verify",path],capture_output=True,text=True)
            if test.returncode and (tag=="now" or "rsqrt" not in test.stderr):
                raise ValueError(test.stderr)
            print(tag,"norm", "accepted" if not test.returncode else test.stderr.splitlines()[0])


if __name__=="__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("previous", type=Path)
    cli.add_argument("current",type=Path)
    opt = cli.parse_args()
    compare_tools(opt.previous.resolve(),opt.current.resolve())
