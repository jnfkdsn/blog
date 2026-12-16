"""A control for single-step latency. Captured addresses, shapes and inputs stay fixed."""

import argparse
import json
from pathlib import Path
from statistics import median

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from engine.qwen3 import Forward
from measure import CASES, MIB, groups, load


def pair(net, tokens, key, repeats):
    spec = CASES[key]
    torch.cuda.empty_cache()
    free = torch.cuda.mem_get_info()[0]
    if 114688 * sum(b * (h + q) for b, h, q in spec) + 768 * MIB > free:
        return dict(
            key=key, skipped="KV + graph reserve exceeds free memory", free=free
        )
    seg = groups(net, tokens, spec, 256)
    step = Forward(seg)
    for _ in range(5):
        step(net)
    target = step(net)
    saved = [g.store[:, :, :, :, start:end].clone() for g, start, end in seg]
    stream = torch.cuda.current_stream()
    stream.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        fixed = step(net)
    # A stale suffix from the eager call must not make a missing write pass.
    for g, start, end in seg:
        g.store[:, :, :, :, start:end].fill_(float("nan"))
    fixed.fill_(float("nan"))
    graph.replay()
    torch.testing.assert_close(target, fixed, rtol=0, atol=0)
    for (g, start, end), reference in zip(seg, saved):
        torch.testing.assert_close(
            g.store[:, :, :, :, start:end], reference, rtol=0, atol=0
        )
    for _ in range(4):
        graph.replay()
    # Capture, warm-up and comparisons are all outside the events.
    start, stop = (
        torch.cuda.Event(enable_timing=True),
        torch.cuda.Event(enable_timing=True),
    )
    start.record()
    stop.record()
    stop.synchronize()
    times = {"eager": [], "graph": []}
    for i in range(repeats):
        for path in ("eager", "graph") if i % 2 == 0 else ("graph", "eager"):
            start.record()
            if path == "eager":
                step(net)
            else:
                graph.replay()
            stop.record()
            stop.synchronize()
            times[path].append(start.elapsed_time(stop))
    return dict(key=key, spec=spec, verified=True, **times)


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--pairs", type=int, default=16)
    args = p.parse_args()
    if args.pairs < 1:
        p.error("positive pair count required")
    with (
        args.output.open("x", encoding="utf-8") as out,
        sdpa_kernel(SDPBackend.FLASH_ATTENTION),
    ):
        net, tokens, meta = load(args.folder)
        print(json.dumps(meta, ensure_ascii=False), file=out, flush=True)
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.default_stream())
        with torch.cuda.stream(stream):
            for key in ("d1x128", "d1x4096", "d4x1024", "two", "skew", "d4x4096"):
                row = pair(net, tokens, key, args.pairs)
                print(json.dumps(row), file=out, flush=True)
                print(
                    key,
                    row.get("skipped") or [median(row[k]) for k in ("eager", "graph")],
                    flush=True,
                )
            stream.synchronize()


if __name__ == "__main__":
    main()
