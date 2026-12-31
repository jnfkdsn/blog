"""Three independent two-rank CPU experiments. No model weights."""

from argparse import ArgumentParser
from datetime import timedelta
import json
import os
from pathlib import Path
import time
from tempfile import TemporaryDirectory

os.environ["GLOO_SOCKET_IFNAME"] = "lo"
import torch
import torch.distributed as dist
import torch.multiprocessing as mp


def gather(x):
    items = [torch.empty_like(x) for _ in range(2)]
    dist.all_gather(items, x.contiguous())
    return torch.stack(items)


def collinear():
    """Control: every error below changes the input to RMSNorm."""
    x = torch.arange(1, 21).float().view(5, 4)

    def norm(z):
        return torch.nn.functional.rms_norm(z, (4,), eps=1e-6)

    ref = norm(4 * x)
    error = {}
    for name, wrong in dict(
        missing=3 * x,
        repeated=5 * x,
        own=torch.cat([2 * x[:4], 3 * x[4:]]),
        no_rank1=2 * x,
    ).items():
        assert not torch.equal(wrong, 4 * x)
        error[name] = (norm(wrong) - ref).abs().max().item()
    return error


def sequence(rank):
    # A and B have 1 position each. C crosses the shard boundary.
    ids = torch.tensor([0, 1, 2, 2, 2, -1, -1, -1])
    i = torch.arange(1, 9).float()
    i[ids < 0] = torch.nan
    one = torch.ones_like(i)
    zero = torch.zeros_like(i)
    part = torch.stack(
        [i, one, zero, -one] if rank == 0 else [zero, -i, 2 * one, one], 1
    )
    part[ids < 0] = torch.nan
    # Build only the residual rows this rank owns.
    j = i.chunk(2)[rank]
    residual = torch.stack([2 + 0 * j, 0 * j, j, 1 + 0 * j], 1)
    shard = torch.empty(4, 4)
    dist.reduce_scatter_single(shard, part)
    u = shard + residual

    # Independent dense formulas. Check each quantity before any normalization.
    valid = list(range(1, 6))
    keep = slice(4 * rank, 4 * rank + 4)
    expected = {
        "part": [[r, 1, 0, -1] if rank == 0 else [0, -r, 2, 1] for r in valid],
        "reduced": [[r, 1 - r, 2, 0] for r in valid],
        "residual": [[2, 0, r, 1] for r in valid],
        "u": [[r + 2, 1 - r, r + 2, 1] for r in valid],
    }
    observed = {}
    for name, tensor in dict(part=part, reduced=shard, residual=residual, u=u).items():
        ref = expected[name] if name == "part" else expected[name][keep]
        observed[name] = tensor[: len(ref)].tolist()
        assert observed[name] == ref, name
        assert torch.isnan(tensor[len(ref) :]).all()
    local = torch.nn.functional.rms_norm(u, (4,), eps=1.0e-6)
    rows = gather(local).flatten(0, 1)
    ref = torch.nn.functional.rms_norm(
        torch.tensor(expected["u"]).float(), (4,), eps=1e-6
    )
    torch.testing.assert_close(rows[:5], ref)
    assert torch.isnan(rows[5:]).all()
    # Exclude padding BEFORE addition. A zero weight would not mask NaN.
    ids = ids.chunk(2)[rank]
    counts = torch.zeros(3, 5)
    mask = ids >= 0
    counts.index_add_(
        0, ids[mask], torch.cat((local[mask], torch.ones(mask.sum(), 1)), 1)
    )
    dist.all_reduce(counts)
    mean = counts[:, :4] / counts[:, 4:]
    torch.testing.assert_close(mean, torch.stack([ref[0], ref[1], ref[2:].mean(0)]))
    return dict(
        ids=ids.tolist(),
        counts=counts[:, 4].tolist(),
        mean=mean.tolist(),
        before_norm=observed,
        rows=rows[:5].tolist(),
        collinear=collinear(),
    )


def sample(rank):
    # Nonnegative unnormalized weights. Zero models a grammar mask.
    w = torch.tensor(
        [[4, 2, 0, 1, 4, 0, 1, 0], [0, 0, 0, 0, 1, 2, 0, 1]], dtype=torch.float64
    )
    z = w.chunk(2, dim=1)[rank].log()
    # Stable descending sort preserves smaller token ID at equal logit.
    k = 2
    order = z.argsort(dim=1, descending=True, stable=True)[:, :k]
    vals = gather(z.gather(1, order)).transpose(0, 1).flatten(1)
    ids = gather(order + 4 * rank).transpose(0, 1).flatten(1)
    top = ids.gather(1, vals.argsort(dim=1, descending=True, stable=True)[:, :k])
    peak = z.amax(1)
    dist.all_reduce(peak, dist.ReduceOp.MAX)
    assert torch.isfinite(peak).all(), "no legal token"
    a = (z - peak[:, None]).exp()
    mass = gather(a.sum(1)).T
    total = mass.sum(1)
    # Targets 4, 5. Each has one owner.
    targets = torch.tensor([4, 5]) - 4 * rank
    logp = torch.full_like(total, -torch.inf)
    valid = (0 <= targets) & (targets < 4)
    logp[valid] = z[valid, targets[valid]]
    dist.all_reduce(logp, dist.ReduceOp.MAX)
    logp = (logp - peak) - total.log()

    # One uniform coordinate per request in global ID order.
    u = torch.tensor([0.6, 0.3], dtype=torch.float64)
    picked = torch.full((2,), -1, dtype=torch.long)
    for j in range(2):
        cdf = mass[j].cumsum(0)
        target = u[j] * cdf[-1]
        owner = int(torch.searchsorted(cdf, target, right=True))
        if rank == owner:
            pos = target - (cdf[0] if owner else 0)
            i = int(torch.searchsorted(a[j].cumsum(0), pos, right=True))
            assert i < 4 and a[j, i] > 0
            picked[j] = 4 * rank + i
    dist.all_reduce(picked, dist.ReduceOp.MAX)

    # Alternative: transpose vocab shards into complete request rows.
    received = torch.empty_like(z)
    dist.all_to_all_single(received, z.contiguous())
    row = received.flatten()
    assert torch.equal(row, w[rank].log())
    p = row.softmax(0)
    index = int(torch.searchsorted(p.cumsum(0), u[rank], right=True))
    assert index == int(picked[rank])
    torch.testing.assert_close(logp[rank], p[[4, 5][rank]].log())
    assert top.tolist() == [[0, 4], [5, 4]]
    return dict(
        top=top.tolist(),
        prob=p.tolist(),
        mass=mass.tolist(),
        u=u.tolist(),
        selected=picked.tolist(),
        target_logp=logp.tolist(),
    )


def empty(rank):
    # Count exchange for an expert on rank 1 while its home batch is empty.
    n = 3 if not rank else 0
    counts = gather(torch.tensor([n])).flatten()
    bucket = next(k for k in (0, 2, 4, 8) if counts.max() <= k)
    sends = [1, 2] if rank == 0 else [0, 0]
    recv = gather(torch.tensor(sends))[:, rank].tolist()
    x = torch.tensor([10, 12, 14] if n else [], dtype=torch.long)
    y = x.new_empty(sum(recv))
    dist.all_to_all_single(y, x, recv, sends)
    result = torch.empty_like(x)
    dist.all_to_all_single(result, y + 100 * rank, sends, recv)
    assert result.tolist() == ([10, 112, 114] if not rank else [])
    return dict(
        real=n,
        bucket=bucket,
        padding=bucket - n,
        received=y.tolist(),
        result=result.tolist(),
    )


def arrival(rank):
    # Same-host monotonic clock only. A host call spans waiting AND communication.
    data = []
    for step in range(4):
        flag = torch.ones(1)
        dist.barrier()
        if rank == step % 2:
            time.sleep(0.015)
        enter = time.monotonic_ns()
        dist.all_reduce(flag)
        end = time.monotonic_ns()
        data.append([enter, end])
        assert int(flag) == 2
    return data


def worker(rank, out, url):
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo", init_method=url, rank=rank, world_size=2, timeout=timedelta(seconds=30)
    )
    try:
        record = dict(
            torch=str(torch.__version__),
            sequence=sequence(rank),
            sample=sample(rank),
            empty=empty(rank),
            arrival=arrival(rank),
        )
        (out / f"{rank}.json").write_text(
            json.dumps(record, indent=2, allow_nan=False) + "\n"
        )
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    p = ArgumentParser()
    p.add_argument("--out", required=True, type=Path)
    out = p.parse_args().out
    out.mkdir(parents=True, exist_ok=False)
    with TemporaryDirectory(dir=out) as tmp:
        mp.spawn(worker, args=(out, (Path(tmp) / "store").resolve().as_uri()), nprocs=2)
