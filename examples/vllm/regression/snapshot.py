"""An allocator snapshot after an independent four-request run. No raw addresses."""

import argparse
import json
from pathlib import Path
from engine import BASE, memory, start
from measure import run_round


def summary():
    import torch

    snap = torch.cuda.memory_snapshot()
    pools = {}
    for seg in snap:
        if seg["device"] != torch.cuda.current_device():
            continue
        # CUDA graphs may own private pools. Keep those separate from default.
        key = str(seg.get("segment_pool_id", "unreported"))
        v = pools.setdefault(
            key,
            dict(
                reserved=0,
                segments=0,
                active=0,
                whole_idle=0,
                split_idle=0,
                largest_idle=0,
            ),
        )
        v["segments"] += 1
        v["reserved"] += seg["total_size"]
        for b in seg["blocks"]:
            if b["state"] == "inactive":
                v["whole_idle" if not seg["active_size"] else "split_idle"] += b["size"]
                v["largest_idle"] = max(v["largest_idle"], b["size"])
            else:
                v["active"] += b["size"]
    return dict(stats=memory(), pools=pools)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("ae", "ag"))
    p.add_argument("model", type=Path)
    p.add_argument("--root", type=Path, default=BASE / "runs/regression")
    a = p.parse_args()
    root = a.root.resolve()
    target = root / ("snapshot-" + a.mode)
    target.mkdir(parents=True)
    e, d = start(a.model, a.mode, "total", root, True)
    try:
        import torch

        d["before"] = summary()
        torch.cuda.reset_peak_memory_stats()
        d["answers"] = run_round(e, "burst")["tokens"]
        d["after"] = summary()
        (target / "run.json").write_text(json.dumps(d, indent=2) + "\n")
        print(d["after"])
    finally:
        e.engine_core.shutdown()
