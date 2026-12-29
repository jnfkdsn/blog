"""Follow two strict exports and one decomposition across actual translation boundaries."""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

import mt
from demo_frontends import DATA, ordinary


class Product(torch.nn.Module):
    def forward(self, x, y):
        return torch.mm(x, y)


def input_relation(tool, root):
    model = Product().eval()
    a = torch.tensor([[2., 0.], [0., 1.]])
    b = torch.tensor([[2., 0.], [1., 0.]])
    for label, sample in (("same", (a, a)), ("clone", (a, a.clone()))):
        ep = torch.export.export(model, sample, strict=True)
        nodes = list(ep.graph.nodes)
        print(label, "inputs", [n.name for n in nodes if n.op == "placeholder"])
        mm, = [n for n in nodes if n.target == torch.ops.aten.mm.default]
        print("  mm operands", [v.name for v in mm.args])
        src = mt.from_export(ep, numerics="ordered_f32")
        methods = [("Python", model), ("export", ep.module()), ("MT", src.reference)]
        if tool:
            methods.append(("CPU", mt.compile(src, output=root/label, tool=tool)))
        for case, inputs in (("sample", sample), ("probe", (a, b))):
            reads = {name: fn(*inputs) for name, fn in methods}
            print(" ", case, {k: v[1, 0].item() for k, v in reads.items()})
            # Import is relative to the received graph. The probe changes the
            # input relation of the first export; report its source result separately.
            if case == "sample" or label == "clone":
                assert torch.equal(reads["Python"], reads["export"])
            assert torch.equal(reads["MT"], reads["export"])
            if tool:
                assert torch.equal(reads["CPU"], reads["MT"])


def decompose(tool, root):
    x = torch.tensor(DATA[0], dtype=torch.float32)
    model = ordinary(torch)
    ep = torch.export.export(model, (x,), strict=True)
    for label, program in (("direct", ep), ("decomposed", ep.run_decompositions())):
        ops = [str(n.target) for n in program.graph.nodes if n.op == "call_function"]
        y = program.module()(x)
        print(label, ops, "Y", y.tolist())
        assert torch.equal(y, model(x))
        try:
            src = mt.from_export(program, numerics="ordered_f32")
        except ValueError as exc:
            if label != "decomposed" or "aten.permute.default" not in str(exc):
                raise
            print("  import rejected:", exc)
            continue
        print("  MT", [step["op"] for step in src.program.graph["steps"]])
        assert torch.equal(y, src.reference(x))
        print("  prepared bytes", src.adapter.preparations[0]["copied_bytes"])
        if tool:
            native = mt.compile(src, output=root/label, tool=tool)
            result = native(x)
            assert torch.equal(result, y)
            print("  CPU", result.tolist())


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--tool", type=Path, help="also build and call CPU libraries")
    args = cli.parse_args()
    if not __debug__:
        cli.error("run without -O to keep comparisons enabled")
    torch.set_num_threads(1)
    print("torch", torch.__version__, "CPU, strict=True")
    print("sample and probe report element [1,0]")
    with TemporaryDirectory() as tmp:
        input_relation(args.tool, Path(tmp))
        decompose(args.tool, Path(tmp))
