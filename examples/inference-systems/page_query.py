"""Export one real head and a short operator trace. Recompute the head offline."""

import argparse
from collections import Counter
import json
from pathlib import Path

from engine.reduction import attend


def capture(folder):
    import torch
    from torch.profiler import profile, ProfilerActivity

    from engine.device_pages import Store, Batch, positions
    from engine.qwen3 import Forward
    from measure import groups, load, MIB

    with torch.inference_mode():
        net, tokens, info = load(folder)
        workspace = torch.empty(128 * MIB, dtype=torch.uint8, device="cuda")
        g, start, end = groups(net, tokens, [(1, 32, 1)], 256)[0]
        store = Store(net, [2, 0, 3, 1])
        store.pool.open("A")
        t = store.pool.reserve("A", end, store.copy)
        page, slot = positions([t], [0], 16)
        store.kv[:, page[:start], :, slot[:start]] = g.store[
            :, :, 0, :, :start
        ].permute(3, 0, 1, 2, 4)
        seg = [(g, start, end)]
        direct = Batch(store, seg, [t], workspace, direct=True)
        gather = Batch(store, seg, [t], workspace, direct=False)
        direct.inspect = True
        Forward(seg, paged=direct)(net)
        torch.cuda.synchronize()
        store.pool.finish("A", t)
        q, _, _, out = direct.first
        layer = store.kv[0]
        ops = {}
        for name, reader in [("gather", gather), ("direct", direct)]:
            reader.read(layer, q)
            torch.cuda.synchronize()
            with profile(activities=[ProfilerActivity.CPU]) as trace:
                reader.read(layer, q)
                torch.cuda.synchronize()
            ops[name] = dict(Counter(e.name for e in trace.events()))
        # Query head 0 uses KV head 0. Only serialize valid slots.
        pages = {}
        for j, p in enumerate(t.pages):
            valid = min(16, end - 16 * j)
            pages[p] = layer[p, :, :valid, 0].float().tolist()
        return dict(
            revision=info["revision"],
            ids=g.ids[0].tolist(),
            head=0,
            q=q[0, 0].float().tolist(),
            pages=pages,
            table=t.pages,
            y=out[0, 0].float().tolist(),
            ops=ops,
        )


def replay(record):
    q = record["q"]
    blocks = [record["pages"][str(p)] for p in record["table"]]
    assert sum(len(k) for k, _ in blocks) == len(record["ids"])
    result = attend(q, blocks)
    full = attend(
        q, [(sum([x[0] for x in blocks], []), sum([x[1] for x in blocks], []))]
    )
    delta = max(abs(x - y) for x, y in zip(result, full, strict=True))
    error = max(abs(x - y) for x, y in zip(result, record["y"], strict=True))
    print("page order", record["table"], "valid", [len(p[0]) for p in blocks])
    print("first four", result[:4])
    print("max absolute difference vs one block", delta, "vs device", error)
    assert delta < 1e-12
    # Same q, already rotated keys. Reordering complete visible pairs preserves
    # the sum. Cropping AFTER a table error can change which pairs are visible.
    a, b, c = blocks
    assert [len(k) for k, _ in blocks] == [16, 16, 1]

    def gap(left, right):
        x, y = attend(q, left), attend(q, right)
        return max(abs(i - j) for i, j in zip(x, y, strict=True))

    def one(block):
        return tuple(v[:1] for v in block)

    swap = gap(blocks, [b, a, c])
    print("swap full pages", swap, "duplicate first", gap(blocks, [a, a, c]))
    print("fixed query, first 17 keys", gap([a, one(b)], [b, one(a)]))
    assert swap < 1e-12


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--capture", type=Path, metavar="MODEL")
    p.add_argument(
        "--file", type=Path, default=Path(__file__).parent / "results/head.json"
    )
    args = p.parse_args()
    if args.capture:
        with args.file.open("x") as out:
            json.dump(
                capture(args.capture), out, allow_nan=False, separators=(",", ":")
            )
            out.write("\n")
    replay(json.loads(args.file.read_text()))
