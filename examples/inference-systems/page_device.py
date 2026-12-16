"""Three storage paths for identical Qwen3 calls. No scheduler or network."""

import argparse
import json
from pathlib import Path
import random
import time

import flashinfer
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from engine.device_pages import Batch, Store, positions
from engine.qwen3 import Forward
from measure import CASES, MIB, groups, load

SHAPES = {
    "short": [(1, 31, 2), (1, 15, 3)],
    **{
        k: CASES[k]
        for k in (
            "d1x128",
            "d1x1024",
            "d1x4096",
            "d4x128",
            "d4x1024",
            "two",
            "skew",
            "d4x4096",
            "d8x128",
            "d8x1024",
            "d8x4096",
        )
    },
}


def relative(x, y):
    x, y = x.float(), y.float()
    if x.shape != y.shape or not torch.isfinite(x).all():
        raise ValueError("bad values or shape")
    return float((x - y).norm() / y.norm())


def tv(x, y):
    return float(
        (x.float().softmax(-1) - y.float().softmax(-1)).abs().sum(-1).max() / 2
    )


def timed(calls, reps):
    """One stream, rotate the first path. A repetition overwrites the same suffix."""
    a, b = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
    for call in calls.values():
        for _ in range(3):
            call()
    a.record()
    b.record()
    b.synchronize()
    names = list(calls)
    values = {k: [] for k in names}
    for i in range(reps):
        j = i % len(names)
        for key in names[j:] + names[:j]:
            a.record()
            calls[key]()
            b.record()
            b.synchronize()
            values[key].append(a.elapsed_time(b))
    return values


def plan_times(batch, reps):
    elapsed = []
    for _ in range(reps):
        torch.cuda.synchronize()
        start = time.perf_counter()
        batch.plan()
        torch.cuda.synchronize()
        elapsed.append((time.perf_counter() - start) * 1e3)
    return elapsed


def capacity(spec, width):
    # Include a spare frame for relocation, plus one follow-up position.
    return 1 + sum(b * ((h + n + width) // width) for b, h, n in spec)


def evaluate(net, tokens, workspace, key, reps):
    spec, width = SHAPES[key], 16
    cap = capacity(spec, width)
    size = 112 * 1024 * sum(b * (h + n + 1) for b, h, n in spec)
    pool_size = 112 * 1024 * cap * width
    torch.cuda.empty_cache()
    free = torch.cuda.mem_get_info()[0]
    info = dict(key=key, spec=spec, pool=pool_size, contiguous=size, free=free)
    if pool_size + size + 512 * MIB > free:
        return dict(info, skipped="two resident controls plus reserve")
    # Initial fill uses the same math as the contiguous baseline in chapter 6.
    seg = groups(net, tokens, [(b, h, n + 1) for b, h, n in spec], 256)
    seg = [(g, h, end - 1) for g, h, end in seg]
    order = list(range(cap))
    random.Random(31).shuffle(order)
    store = Store(net, order)
    pool = store.pool
    owners, starts, drafts = [], [], []
    for g, start, end in seg:
        for row in range(len(g.ids)):
            owner = len(owners)
            owners.append(owner)
            starts.append(start)
            pool.open(owner)
            t = pool.reserve(owner, start, store.copy)
            p, s = positions([t], [0], width)
            store.kv[:, p, :, s] = g.store[:, :, row, :, :start].permute(3, 0, 1, 2, 4)
            torch.cuda.synchronize()
            pool.finish(owner, t)
            drafts.append(pool.reserve(owner, end - start, store.copy))
    gather = Batch(store, seg, drafts, workspace, direct=False)
    direct = Batch(store, seg, drafts, workspace, direct=True)
    operators = {
        "continuous": Forward(seg),
        "gather": Forward(seg, paged=gather),
        "direct": Forward(seg, paged=direct),
    }
    calls = {name: (lambda op=op: op(net)) for name, op in operators.items()}
    target = calls["continuous"]()
    suffix = torch.cat(
        [
            g.store[:, :, r, :, start:end].permute(0, 3, 1, 2, 4)
            for g, start, end in seg
            for r in range(len(g.ids))
        ],
        dim=1,
    )
    checks = {}
    for name, obj in (("gather", gather), ("direct", direct)):
        obj.inspect = True
        p, s = obj.where
        store.kv[:, p, :, s] = float("nan")
        y = calls[name]()
        obj.inspect = False
        observed = store.kv[:, p, :, s].movedim(0, 1)
        checks[name] = dict(
            tv=tv(y, target),
            same_top=bool(torch.equal(y.argmax(-1), target.argmax(-1))),
            kv_l2=relative(observed, suffix),
        )
    query, k, v, first_out = direct.first
    assert torch.equal(query, gather.first[0])
    checks["first_layer_l2"] = relative(first_out, gather.first[3])
    assert checks["first_layer_l2"] < 0.025
    store0 = store.kv[0]
    info["checks"] = checks
    info["descriptor"] = direct.descriptor
    info["plan_wall_ms"] = plan_times(direct, reps)
    # Only attention on the real first-layer query. The gather path includes its copy.
    info["layer_ms"] = timed(
        {
            "write": lambda: direct.write(store0, k, v),
            "gather": lambda: gather.read(store0, query),
            "direct": lambda: direct.read(store0, query),
        },
        reps,
    )
    info["gather_bytes_per_layer"] = sum(t.length for t in drafts) * 4096
    info["forward_ms"] = timed(calls, reps)
    # Select one producer explicitly, regardless of which path was timed last.
    calls["direct"]()
    torch.cuda.synchronize()
    for owner, t in zip(owners, drafts):
        pool.finish(owner, t)
    # Consume the same next token before and after moving one physical page.
    follow = [(g, end, end + 1) for g, start, end in seg]
    before = [pool.reserve(o, 1, store.copy) for o in owners]
    baseline = Batch(store, follow, before, workspace, direct=True)
    previous = Forward(follow, paged=baseline)(net)
    torch.cuda.synchronize()
    for owner, t in zip(owners, before):
        pool.finish(owner, t, abort=True)
    info["moved"] = pool.move(0, 0, store.copy)
    store.kv[:, info["moved"][0]].fill_(float("nan"))
    more = [pool.reserve(o, 1, store.copy) for o in owners]
    follow_batch = Batch(store, follow, more, workspace, direct=True)
    actual = Forward(follow, paged=follow_batch)(net)
    reference = Forward(follow)(net)
    info["move_exact"] = bool(torch.equal(actual, previous))
    assert info["move_exact"]
    info["followup_tv"] = tv(actual, reference)
    info["followup_top_equal"] = bool(
        torch.equal(actual.argmax(-1), reference.argmax(-1))
    )
    torch.cuda.synchronize()
    for owner, t in zip(owners, more):
        pool.finish(owner, t)
    if not torch.isfinite(actual).all():
        raise ValueError("nonfinite output")
    return info


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--case", action="append", choices=SHAPES)
    p.add_argument("--reps", type=int, default=9)
    args = p.parse_args()
    if args.reps < 1:
        p.error("positive repeats required")
    with (
        args.output.open("x", encoding="utf-8") as out,
        sdpa_kernel(SDPBackend.FLASH_ATTENTION),
    ):
        net, tokens, meta = load(args.folder)
        workspace = torch.empty(128 * MIB, device="cuda", dtype=torch.uint8)
        meta.update(
            flashinfer=flashinfer.__version__,
            workspace=workspace.nbytes,
            backend="fa2",
            width=16,
            reserve_mib=512,
            reps=args.reps,
        )
        print(json.dumps(meta, ensure_ascii=False), file=out, flush=True)
        for key in args.case or SHAPES:
            result = evaluate(net, tokens, workspace, key, args.reps)
            print(json.dumps(result, allow_nan=False), file=out, flush=True)
            print(key, result.get("skipped") or result["checks"], flush=True)


if __name__ == "__main__":
    main()
