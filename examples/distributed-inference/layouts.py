"""An inspectable integer example with PyTorch DTensor on two CPU ranks."""

from pathlib import Path
import os
import sys
import tempfile

from run import pair, save


def work(rank, store_path, root):
    import torch
    import torch.distributed as dist
    from datetime import timedelta
    from torch.distributed.tensor import (
        DTensor,
        DeviceMesh,
        Shard,
        Partial,
        Replicate,
        distribute_tensor,
    )
    from engine import elect

    dist.init_process_group(
        "gloo",
        store=dist.FileStore(store_path, 2),
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=45),
    )
    try:
        mesh = DeviceMesh("cpu", [0, 1])
        x = torch.tensor([2, -1, 3])
        w = torch.tensor([[1, 2], [4, 1], [-1, 3]])
        s = (slice(0, 2), slice(2, None))[rank]
        y = x[s] @ w[s]
        b = torch.tensor([1, -2])

        def partial(z):
            return DTensor.from_local(z, mesh, [Partial()], run_check=False)

        def redistribute(v, dst):
            return v.redistribute(placements=[dst]).to_local().tolist()

        result = dict(
            rank=rank,
            partial=y.tolist(),
            complete=redistribute(partial(y), Replicate()),
            shard=redistribute(partial(y), Shard(0)),
            wrong=redistribute(partial(y + b), Replicate()),
            correct=(x @ w + b).tolist(),
        )
        assert result["complete"] == [-5, 12] and result["shard"] == [[-5], [12]][rank]
        assert result["wrong"] == [-3, 8] and result["correct"] == [-4, 10]
        for n in (5, 1):
            sh = distribute_tensor(torch.arange(n) + 10, mesh, [Shard(0)])
            result[str(n)] = dict(
                local=sh.to_local().tolist(), gathered=redistribute(sh, Replicate())
            )
            assert result[str(n)]["gathered"] == list(range(10, 10 + n))
        logits = [torch.tensor([-4.0, -1.0, -1.0]), torch.tensor([-1.0, -3.0])][rank]
        result["tie"] = elect(logits, rank * 3)
        assert result["tie"][0] == 1
        save(root / f"layout{rank}.json", result)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    if len(sys.argv) == 1:
        os.environ.setdefault("GLOO_SOCKET_IFNAME", "lo")
        with tempfile.TemporaryDirectory() as tmp:
            pair("layouts.py", tmp, tmp)
            for r in [0, 1]:
                print((Path(tmp) / f"layout{r}.json").read_text())
    else:
        work(int(sys.argv[1]), sys.argv[2], Path(sys.argv[3]))
