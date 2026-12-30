"""One worker process. Only rank zero writes the outgoing stream."""

from datetime import timedelta
import json
from pathlib import Path
import resource
import sys

import torch
import torch.distributed as dist

from engine import ReplicaShard
from run import save
from weights import SMALL, QWEN, load, interval


def peak():
    # Linux: KiB, high-water mark since process start.
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss


@torch.no_grad()
def work(rank, store_path, root, model, mode):
    cfg = json.loads((root / "request.json").read_text())
    c = QWEN if model else SMALL
    fixed = mode == "fixed"
    teacher = (
        json.loads((root / "teacher.json").read_text())["tokens"] if fixed else None
    )
    before = peak()
    w, shared = load(Path(model) if model else None, rank, cfg["cut"])
    reduce = None
    if cfg.get("reduction") == "ring":
        from collectives.ring import ring_sum

        reduce = ring_sum
    worker = ReplicaShard(c, w, rank, cfg["fault"], reduce, cfg.get("last_only", False))
    meta = dict(
        rank=rank,
        torch=str(torch.__version__),
        threads=torch.get_num_threads(),
        table=shared,
        weight_bytes=sum(t.numel() * t.element_size() for t in w.values()),
        kv_heads=interval(c.kv_heads, rank),
        vocabulary=interval(c.vocab, rank),
        channels=interval(c.ffn, rank, cfg["cut"]),
        steps=[],
    )
    loaded = peak()
    dist.init_process_group(
        "gloo",
        store=dist.FileStore(store_path, 2),
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=60),
    )
    try:
        ids = cfg["prompt"]
        for i in range(cfg["steps"]):
            step, trace = worker.step(torch.tensor(ids), audit=fixed)
            step["input"] = ids
            meta["steps"].append(step)
            if fixed:
                torch.save(trace, root / f"rank{rank}-{i}.pt")
                del trace
            elif rank == 0:
                with (root / "stream.jsonl").open("a") as f:
                    print(json.dumps({"step": i, "token": step["token"]}), file=f)
            ids = [teacher[i] if fixed else step["token"]]
        meta["rss_peak_kib"] = [before, loaded, peak()]
        save(root / f"{mode}{rank}.json", meta)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    _, rank, store_path, root, model, mode = sys.argv
    work(int(rank), store_path, Path(root), model, mode)
