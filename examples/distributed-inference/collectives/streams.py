"""Optional single-GPU control. No NCCL, peer device or network required."""

import argparse
import json
from pathlib import Path
from statistics import median

import torch


@torch.no_grad()
def collect():
    assert torch.cuda.is_available()
    n = 4096
    torch.manual_seed(741)
    opts = dict(device="cuda", dtype=torch.float16)
    a, b, source = [torch.randn(n, n, **opts) for _ in range(3)]
    product = torch.empty_like(a)
    target = torch.empty_like(source, device="cpu", pin_memory=True)
    reference = torch.mm(a, b)
    host_reference = source.cpu()
    control, compute, dma = [torch.cuda.Stream() for _ in range(3)]
    begin, ca, cb, da, db, end = [
        torch.cuda.Event(enable_timing=True) for _ in range(6)
    ]
    torch.cuda.synchronize()

    def trial(serial):
        # The beginning orders both streams. The end waits for both.
        begin.record(control)
        with torch.cuda.stream(compute):
            compute.wait_event(begin)
            ca.record()
            torch.mm(a, b, out=product)
            cb.record()
        with torch.cuda.stream(dma):
            dma.wait_event(cb if serial else begin)
            da.record()
            target.copy_(source, non_blocking=True)
            db.record()
        control.wait_event(cb)
        control.wait_event(db)
        end.record(control)
        end.synchronize()
        return [round(begin.elapsed_time(e), 6) for e in (ca, cb, da, db, end)]

    for serial in (False, True):
        # Poison both destinations to check an isolated run of each order.
        product.fill_(float("nan"))
        target.fill_(float("nan"))
        torch.cuda.synchronize()
        trial(serial)
        assert torch.equal(product, reference) and torch.equal(target, host_reference)
    for i in range(12):
        trial(i % 2 == 0)
    pairs = []
    for i in range(30):
        order = ["serial", "parallel"] if i % 2 == 0 else ["parallel", "serial"]
        pairs.append({kind: trial(kind == "serial") for kind in order})
    assert torch.equal(product, reference) and torch.equal(target, host_reference)
    return dict(
        device=torch.cuda.get_device_name(),
        torch=str(torch.__version__),
        cuda=torch.version.cuda,
        n=n,
        copy_bytes=source.numel() * source.element_size(),
        fields_ms=["mm_begin", "mm_end", "copy_begin", "copy_end", "join"],
        pairs=pairs,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True, help="new JSON file")
    out = p.parse_args().out
    data = collect()
    with out.open("x") as f:
        print(json.dumps(data, indent=2), file=f)
    print(
        data["device"],
        "median paired difference (ms)",
        median(t["serial"][-1] - t["parallel"][-1] for t in data["pairs"]),
    )
