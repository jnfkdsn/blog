"""Move a real request from TP head sharding to two paged position shards."""

from argparse import ArgumentParser
from datetime import timedelta
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ["GLOO_SOCKET_IFNAME"] = "lo"
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from run import PROMPT
from engine import ReplicaShard
from weights import SMALL, QWEN, load
from pages import Pages


def request(model):
    return PROMPT if model else [0, 16, 9, 11, 8, 3, 7, 2, 12]


@torch.no_grad()
def worker(rank, root, model, uri):
    torch.set_num_threads(1)
    c = QWEN if model else SMALL
    w, _ = load(model, rank, c.ffn // 2)
    dist.init_process_group(
        "gloo", rank=rank, world_size=2, init_method=uri, timeout=timedelta(seconds=90)
    )
    try:
        branches = {}
        for mode in ["free", "heads", "fixed", "duplicate"]:
            shard = ReplicaShard(c, w, rank, "none")
            start, prompt = shard.step(torch.tensor(request(model)), audit=True)
            selected = [start["token"]]
            traces = [prompt]
            if mode != "heads":
                bank = Pages(rank, shard.cache, mode == "duplicate")
                shard.partition = bank
                shard.cache = [None] * c.layers
                moved = [bank.ordered(i) for i in range(c.layers)]
            inputs = []
            for i in range(3):
                # First two branches generate independently. Last two use TP inputs.
                token = (
                    selected[-1]
                    if mode in ["free", "heads"]
                    else branches["heads"]["selected"][i]
                )
                inputs.append(token)
                y, t = shard.step(torch.tensor([token]), audit=True)
                selected.append(y["token"])
                traces.append(t)
            result = dict(selected=selected, inputs=inputs, trace=traces)
            if mode != "heads":
                result.update(
                    moved=moved,
                    sent=bank.sent,
                    writes=bank.writes,
                    reserved=bank.pool.nbytes,
                    traffic=bank.traffic,
                )
            branches[mode] = result
        torch.save(branches, root / f"rank{rank}.pt")
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=False)
    with TemporaryDirectory(dir=a.out) as tmp:
        mp.spawn(
            worker, (a.out, a.model, (Path(tmp) / "store").resolve().as_uri()), nprocs=2
        )
    from inspect_move import compare

    compare(a.out, a.model)
