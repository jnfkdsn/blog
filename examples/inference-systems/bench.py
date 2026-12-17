"""Trace-driven experiments. Timings include the host. No network or tokenizer."""

import argparse
import json
from pathlib import Path

import flashinfer
import torch

from engine.device_engine import Device
from engine.driver import drive
from measure import load
from serve import workspace

ROOT = Path(__file__).parent


def specs(name, gap, groups):
    if name in ("conv", "code"):
        if gap is not None:
            raise ValueError("Azure uses its recorded inter-arrival times")
        trace = json.loads((ROOT / "cases/azure.json").read_text())
        return trace["traces"][name]["requests"]
    if name == "interrupt":
        # The decode has a short head start. Check the actual mixed turns.
        return [[0, 128, 32], [0, 128, 32], [180, 2048, 4]]
    if name == "warm":
        return [[0, 128, 3], [0, 512, 3], [0, 16, 2]]
    gap = 48 if gap is None else gap
    # Same first and last planned timestamps in both modes.
    pattern = [(128, 16)] * 5 + [(2048, 16)] * 2 + [(128, 128)]
    jobs = []
    for i, (p, g) in enumerate(pattern * groups):
        tick = i if name == "steady" else (i // 8) * (8 * groups - 1) / (groups - 1)
        jobs.append([round(gap * tick, 3), p, g])
    return jobs


def inputs(tokens, rows):
    # Each request reads a cyclic slice of a fixed 19-token string.
    return {
        str(i): dict(
            at=at, ids=[tokens[(j + 3 * i) % len(tokens)] for j in range(p)], limit=g
        )
        for i, (at, p, g) in enumerate(rows)
    }


def run(net, work, tokens, name, gap, groups, chunk, budget, pages, policy):
    jobs = specs(name, gap, groups)
    if name in ("conv", "code") and policy == "reserve":
        raise ValueError("do not give the policy the observed future length")
    cases = inputs(tokens, jobs)
    if any(p + g - 1 > 16 * pages for _, p, g in jobs):
        raise ValueError("a single request exceeds capacity")
    gpu = Device(net, work, pages)
    # Warm up on the same empty pool, with no retained prefixes.
    drive(
        gpu,
        inputs(tokens, specs("warm", None, groups)),
        budget=budget,
        chunk=chunk,
        policy=policy,
    )
    trace = drive(gpu, cases, budget=budget, chunk=chunk, policy=policy)
    return dict(name=name, jobs=jobs, trace=trace)


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument(
        "names", nargs="+", choices=["steady", "burst", "conv", "code", "interrupt"]
    )
    p.add_argument(
        "--gap", type=float, help="ms between planned requests for steady mode"
    )
    p.add_argument("--groups", type=int, default=12)
    p.add_argument("--pages", type=int, default=600)
    p.add_argument("--rows", type=int, default=512)
    p.add_argument("--chunk", type=int, nargs="+", default=[256])
    p.add_argument("--policy", choices=["reserve", "evict"], default="evict")
    a = p.parse_args()
    if a.groups < 2 or (a.gap is not None and not 0 <= a.gap < 1e6):
        p.error("need at least two groups and a finite, nonnegative gap")
    net, tokens, info = load(a.folder)
    work = workspace(a.pages)
    info.update(flashinfer=flashinfer.__version__, read="fa2", audit=False)
    with a.output.open("x", encoding="utf8") as out:

        def log(data):
            print(
                json.dumps(
                    data, ensure_ascii=False, allow_nan=False, separators=(",", ":")
                ),
                file=out,
                flush=True,
            )

        log(info)
        for name in a.names:
            for chunk in a.chunk:
                data = run(
                    net,
                    work,
                    tokens,
                    name,
                    a.gap,
                    a.groups,
                    chunk,
                    a.rows,
                    a.pages,
                    a.policy,
                )
                log(data)
                turns = data["trace"]["turns"]
                print(
                    name,
                    chunk,
                    len(turns),
                    len([1 for t in turns if t["evict"]]),
                    round(turns[-1]["end"], 2),
                    flush=True,
                )


if __name__ == "__main__":
    main()
