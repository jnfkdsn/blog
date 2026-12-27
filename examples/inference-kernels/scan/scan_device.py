"""A three-launch segmented recurrence. Use --ncu DIR for separate hardware counters."""

import argparse
import csv
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch
import triton
import triton.language as tl

from device import device, measure

REPS = 8
MODES = ["save", "redo"]
METRICS = [
    "sm__ctas_launched.sum",
    "smsp__inst_executed.sum",
    "l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum",
    "l1tex__t_sectors_pipe_lsu_mem_global_op_st.sum",
    "l1tex__t_sectors_pipe_lsu_mem_local_op_ld.sum",
    "l1tex__t_sectors_pipe_lsu_mem_local_op_st.sum",
    "dram__bytes_write.sum",
]


@triton.jit
def _join(a, b, c, d):
    return c * a, c * b + d


@triton.jit
def _tile(
    A,
    B,
    U,
    V,
    X,
    Y,
    End,
    Out,
    T: tl.constexpr,
    M: tl.constexpr,
    L: tl.constexpr,
    SAVE: tl.constexpr,
    FIRST: tl.constexpr,
):
    block = tl.program_id(0)
    pos = tl.arange(0, M)
    t = block % L * M + pos
    i = block // L * T + t
    if FIRST or not SAVE:
        a = tl.load(A + i, t < T, 1.0)
        b = tl.load(B + i, t < T, 0.0)
        u, v = tl.associative_scan((a, b), axis=0, combine_fn=_join)
    else:
        u = tl.load(U + i, t < T, 1.0)
        v = tl.load(V + i, t < T, 0.0)
    if FIRST:
        if SAVE:
            tl.store(U + i, u, t < T)
            tl.store(V + i, v, t < T)
        tl.store(X + block + pos * 0, u, pos == M - 1)
        tl.store(Y + block + pos * 0, v, pos == M - 1)
    else:
        prev = tl.load(End + block - 1, block % L > 0, 0.0)
        tl.store(Out + i, u * prev + v, t < T)


@triton.jit
def _between(X, Y, End, L: tl.constexpr, N: tl.constexpr):
    pos = tl.arange(0, N)
    i = tl.program_id(0) * L + pos
    a = tl.load(X + i, pos < L, 1.0)
    b = tl.load(Y + i, pos < L, 0.0)
    _, v = tl.associative_scan((a, b), axis=0, combine_fn=_join)
    tl.store(End + i, v, pos < L)


def problem(d, t):
    r = np.random.default_rng(280)
    a = r.uniform(0.88, 1, size=(d, t)).astype("f")
    b = r.normal(size=(d, t)).astype("f")
    starts = {i: r.normal(size=d) for i in (0, 255, 256, 513, 8189, t - 3) if 0 <= i < t}
    h = np.zeros(d)
    y = np.empty_like(a, dtype="d")
    for i in range(t):
        h = a[:, i] * starts.get(i, h) + b[:, i]
        y[:, i] = h
    for i, x in starts.items():
        b[:, i] += a[:, i] * x
        a[:, i] = 0
    return [torch.from_numpy(v).cuda() for v in (a, b, y)]


def program(a, b, m, save):
    d, t = a.shape
    blocks = triton.cdiv(t, m)
    u, v = [torch.empty_like(a) for _ in range(2)] if save else (None, None)
    x, y, end = [a.new_empty(d * blocks) for _ in range(3)]
    out = torch.empty_like(a)

    def run():
        _tile[(d * blocks,)](a, b, u, v, x, y, end, out, t, m, blocks, save, True)
        _between[(d,)](x, y, end, blocks, triton.next_power_of_2(blocks))
        _tile[(d * blocks,)](a, b, u, v, x, y, end, out, t, m, blocks, save, False)
        return out, end.view(d, blocks)

    return run


def worker(mode):
    info = device(1600)
    info["triton"] = triton.__version__
    record = {"device": info}
    for t in [16384] if mode else [777, 16384]:
        d = 128
        a, b, ref = problem(d, t)
        checks, cases = {}, {}
        for m in (256,) if mode else (128, 256, 512):
            for path in [mode] if mode else MODES:
                name = path + str(m)
                f = program(a, b, m, path == "save")
                out, end = f()
                idx = torch.arange(end.shape[1], device="cuda") * m + m - 1
                truth = ref[:, idx.clamp_max(t - 1)]
                errs = [float((z - y).abs().max()) for z, y in ((out, ref), (end, truth))]
                assert max(errs) < 2e-5, errs
                cases[name] = f
                checks[name] = errs
        if mode:
            for _ in range(5):
                f()
            torch.cuda.synchronize()
            torch.cuda.profiler.start()
            for _ in range(REPS):
                f()
            torch.cuda.synchronize()
            torch.cuda.profiler.stop()
            return
        record[str(t)] = dict(errors=checks, times=measure(cases, repeat=REPS))
    print(json.dumps(record, indent=2))


def counters(folder, read, only):
    folder.mkdir(parents=True, exist_ok=True)
    result = {}
    for case in MODES:
        name = folder / ("scan-" + case)
        if not read and (not only or case == only):
            subprocess.run(
                [
                    "ncu",
                    "--replay-mode",
                    "app-range",
                    "--cache-control",
                    "none",
                    "--clock-control",
                    "none",
                    "--metrics",
                    ",".join(METRICS),
                    "--export",
                    name,
                    sys.executable,
                    __file__,
                    "--case",
                    case,
                ],
                check=True,
            )
        raw = subprocess.check_output(
            ["ncu", "-i", name.with_suffix(".ncu-rep"), "--print-units", "base", "--csv"]
        ).decode()
        name.with_suffix(".csv").write_text(raw)
        rows = [r for r in csv.DictReader(raw.splitlines()) if r.get("Metric Name") in METRICS]
        assert len(rows) == len(METRICS)
        values = {r["Metric Name"]: int(r["Metric Value"].replace(",", "")) for r in rows}
        assert set(values) == set(METRICS)
        result[case] = values
    (folder / "counters.json").write_text(
        json.dumps(dict(calls=REPS, counts=result), indent=2) + "\n"
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", choices=MODES)
    ap.add_argument("--ncu", type=Path)
    ap.add_argument("--read", action="store_true")
    opt = ap.parse_args()
    if opt.ncu:
        counters(opt.ncu, opt.read, opt.case)
    else:
        worker(opt.case)
