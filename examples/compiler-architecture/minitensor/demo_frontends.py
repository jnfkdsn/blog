"""One library with three callers, then a linear layer with a mutable weight."""
import argparse
import json
from pathlib import Path

import mt

ROOT = Path(__file__).resolve().parent
DATA = json.loads((ROOT / "inputs/pair.json").read_text())
SPECS = [mt.TensorSpec(s) for s in [(2, 3), (3, 2), (2,)]]


@mt.function
def forward(x, w, b):
    c = x @ w
    return c, mt.relu(mt.bias_add(c, b))


@mt.function
def last(x, w, b):
    return mt.relu(x @ w + b)


def save(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")


def named_block(torch, kind):
    class Block(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.tensor(DATA[1], dtype=torch.float32),
                                             requires_grad=False)
            self.register_buffer("bias", torch.tensor(DATA[2], dtype=torch.float32))

        def forward(self, x):
            c = torch.mm(x, self.weight)
            y = torch.relu(c + self.bias)
            if kind == "dict":
                return {"pre": c, "post": y}
            if kind == "reverse":
                return y, c
            return c, y

    return Block().eval()


def ordinary(torch, k=3, n=2):
    model = torch.nn.Sequential(torch.nn.Linear(k, n), torch.nn.ReLU()).eval()
    model.requires_grad_(False)
    if (k, n) == (3, 2):
        model[0].weight.copy_(torch.tensor(DATA[1]).t())
        model[0].bias.copy_(torch.tensor(DATA[2]))
    return model


def check_torch(path, tool, pair):
    import torch

    torch.set_num_threads(1)
    x = torch.tensor(DATA[0], dtype=torch.float32)
    print("torch", torch.__version__, "CPU")
    for kind in ("tuple", "dict"):
        ep = torch.export.export(named_block(torch, kind), (x,), strict=True)
        source = mt.from_export(ep, numerics="ordered_f32")
        save(path / f"{kind}.json", source.program.schema)
        fn = mt.attach(source, path / "pair/model.so")
        assert fn.library.graph == pair.library.graph
        result = fn(x)
        assert type(result) is (dict if kind == "dict" else tuple)
        if kind == "dict":
            assert list(result) == ["pre", "post"]
        torch.testing.assert_close(result, ep.module()(x), atol=0, rtol=0)
        torch.testing.assert_close(result, source.reference(x), atol=0, rtol=0)
        c, y = result.values() if kind == "dict" else result
        print("pair/model.so wrapper", kind, "slots", [a.name for a in source.program.inputs],
              "C", c.tolist(), "Y", y.tolist())
        before = y.clone()
        changed = fn(2*x)
        torch.testing.assert_close(changed, ep.module()(2*x), atol=0, rtol=0)
        c.zero_()
        assert torch.equal(y, before)
        ep.state_dict["bias"][1] += 20
        new = fn(x)
        torch.testing.assert_close(new, ep.module()(x), atol=0, rtol=0)
        assert torch.equal(y, before)
        print("bias[1] += 20, new Y", (new["post"] if kind == "dict" else new[1]).tolist())
        new_c, new_y = new.values() if kind == "dict" else new
        new_y.zero_()
        assert torch.equal(new_c, torch.tensor([[3., -16.], [7., 2.]]))
        assert torch.equal(x, torch.tensor(DATA[0], dtype=torch.float32))

    ep = torch.export.export(ordinary(torch), (x,), strict=True)
    src = mt.from_export(ep, numerics="ordered_f32")
    assert src.program.graph == mt.trace(last, SPECS).program.graph
    model = mt.compile(src, output=path/"linear", tool=tool)
    old = src.flatten(x)
    save(path/"bound.json", old)
    y = model(x)
    print("linear prepared", src.adapter.preparations, "Y", y.tolist())
    assert torch.equal(y, ep.module()(x))
    assert torch.equal(y, src.reference(x))
    ep.state_dict["0.weight"][0, 0] += 1
    new = model(x)
    print("updated prepared", src.adapter.preparations, "Y", new.tolist())
    assert torch.equal(new, ep.module()(x))
    assert torch.equal(new, src.reference(x))
    assert mt.attach(mt.trace(last, SPECS), path/"linear/model.so")(*old) == y.tolist()
    assert y[:, 0].tolist() == [4., 8.] and new[:, 0].tolist() == [5., 12.]
    save(path/"updated.json", src.flatten(x))
    new.fill_(0)
    assert y[:, 0].tolist() == [4., 8.]
    print("earlier Y after overwrite", y.tolist())


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--tool", type=Path, default=ROOT / "runs/build/mt-opt")
    cli.add_argument("--output", type=Path, default=ROOT / "runs/frontends")
    cli.add_argument("--torch", action="store_true")
    args = cli.parse_args()
    args.output.mkdir(parents=True)
    pair = mt.compile(forward, inputs=SPECS, output=args.output/"pair", tool=args.tool)
    assert pair(*DATA) == pair.source.reference(*DATA) == ([[3, -16], [7, 2]], [[4, 0], [8, 4]])
    print("DSL returns", pair.library.graph["returns"], pair(*DATA))
    if args.torch:
        check_torch(args.output, args.tool, pair)
