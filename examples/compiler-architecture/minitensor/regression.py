"""Compare the same requests across the static, deployed and resident paths."""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import batch
import mt
from reference.native import check_writes
from reference.scalar import compare, interpret
from residency import Replay, read
from schedules import layer
from targets.resident import Service
from tensors import center
from test_service import ask
from test_targets import check, inputs, layer as target_layer


def rows(root, tool):
    # Same graph and argument values, once as a whole and again as row blocks.
    package = root / "batch"
    batch.build(package, tool)
    for m in range(2, 9):
        x = [[1., 3., 5.], [2**24, 1., -2**24]] + [[i, -i, .5] for i in range(2, m)]
        w, b = [[1., .5], [1., .125], [1., -.75]], [1., 2.]
        for op, fn, sig, args in [
            ("linear", layer, [(m,3), (3,2), (2,)], [x,w,b]),
            ("center", center, [(m,3)], [x])
        ]:
            src = mt.trace(fn, [mt.TensorSpec(s) for s in sig])
            graph = src.program.graph
            whole = mt.compile(src, output=root/f"{op}-{m}", tool=tool, opt="auto")
            expected = interpret(graph, args)
            outputs = check_writes(whole.library, graph, args, expected)
            static = [v.read() for v in outputs]
            for host in ("direct", "plan"):
                tag, result = ask(package/"service", op, host, args)
                compare(graph, result, static)
                block = 4 if m % 4 == 0 else 1
                calls = m // block * (2 if op == "linear" else 1)
                assert tag == ("four" if block == 4 else "one") + f" {calls}", tag
            print(op, m, "static = direct = plan", tag)


def pairs(src, bundle, device):
    def unexpected_cpu(x, snapshot):
        raise AssertionError("resident request went to the CPU")

    svc = Service(device, unexpected_cpu)
    for i in range(7):
        x, w, b = inputs(8,3,5)
        x[0][0] += i
        if i % 2:
            new = ([[v-2 for v in row] for row in w], b)
        else:
            new = (w, [v+8 for v in b])
        # Independent CPU invocations, with the same two parameter snapshots.
        oracle = {}
        for ticket, (weights, bias) in [("early", (w,b)), ("late", new)]:
            results, _ = check(bundle, [(x,weights,bias)], "cpu", disable_device=True)
            oracle[ticket] = results[0]
            svc.publish(weights,bias)
            pending = svc.begin(ticket, x, seed=(ticket=="early"))
            assert pending is None
        assert oracle["early"] != oracle["late"]
        for ticket in ("late", "early"):
            y = read(svc.finish(ticket), [8,5])
            compare(src.program.graph, [y], oracle[ticket])
        assert not svc.pending and set(svc.copies)==set(svc.keys(svc.active))
    assert device.waits == 28


def run(root, tool, gpu):
    rows(root, tool)
    src = target_layer(8,3,5,"Y")
    bundle = mt.compile(src, output=root/"target", tool=tool, target="auto")
    pairs(src, bundle, Replay(src))
    print("14 static / direct / plan cases, 14 CPU / resident replay cases")
    if gpu:
        if not (bundle.dest/"device").is_file():
            raise RuntimeError("need a build with CUDA enabled")
        from targets.driver import Device
        with Device(bundle.dest) as device:
            pairs(src, bundle, device)
        print("14 CPU / CUDA resident cases")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--tool",type=Path,default=Path("runs/build/mt-opt"))
    cli.add_argument("--gpu",action="store_true",help="also run the resident path on CUDA")
    opts = cli.parse_args()
    if not __debug__:
        cli.error("run without -O")
    with TemporaryDirectory() as tmp:
        run(Path(tmp), opts.tool.resolve(), opts.gpu)
