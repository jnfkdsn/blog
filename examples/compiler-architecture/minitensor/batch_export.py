"""Feed independently exported static models to one deployed row program."""
import argparse
from pathlib import Path

import torch
import mt
from demo_frontends import ordinary, DATA
from reference.scalar import compare, interpret
from test_service import ask


def run(root):
    torch.set_num_threads(1)
    model = ordinary(torch)
    print("torch", torch.__version__)
    for m in (2, 5, 8):
        x = torch.tensor(DATA[0], dtype=torch.float32).repeat(4,1)[:m]
        ep = torch.export.export(model, (x,), strict=True)
        src = mt.from_export(ep, numerics="ordered_f32")
        saved = src.flatten(x)
        assert saved == [x.tolist(), DATA[1], DATA[2]]
        model[0].weight[0,0] += 1
        latest = src.flatten(x)
        assert saved[1][0][0] + 1 == latest[1][0][0]
        for label, args in (("saved", saved), ("latest", latest)):
            route, actual = ask(root/"service", "linear", "plan", args)
            want = interpret(src.program.graph, args)
            compare(src.program.graph, actual, want)
            print(m, label, route, "first column", [row[0] for row in actual[0][:2]])
        model[0].weight[0,0] -= 1


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    run(cli.parse_args().root)
