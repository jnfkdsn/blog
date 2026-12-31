"""Three routes for a packed prefill, then a longer MQA decode. Two CPU ranks."""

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
from run import save
from partial import exchange, merge, partial, by_head


def dense(q, kv, mask):
    # Independent FP64 computation. Queries in these comparisons are nonempty.
    group = torch.arange(q.size(1)) // (q.size(1) // kv.size(1))
    k, v = kv.double().unbind(2)
    scores = (q.double().transpose(0, 1) @ k[:, group].permute(1, 2, 0)) / q.size(
        -1
    ) ** 0.5
    scores.masked_fill_(~mask, -torch.inf)
    assert mask.any(-1).all()
    return (scores.softmax(-1) @ v[:, group].transpose(0, 1)).transpose(0, 1)


def copy_both(x, ledger):
    return torch.cat(exchange([x, x], [len(x)] * 2, ledger))


def by_sequence(q, kv, local_mask, ledger):
    # Rows of q start in source order. Return each partial to its query owner.
    answer = partial(copy_both(q, ledger), kv, local_mask)
    received = exchange(answer.chunk(2), [len(q)] * 2, ledger)
    return merge(torch.stack(received))[0]


def transpose(q, kv, mask, ledger):
    def gather_time(x):
        return torch.cat(exchange(x.chunk(2, dim=1), [len(x)] * 2, ledger))

    out = partial(gather_time(q), gather_time(kv), mask)[..., :-1]
    return torch.cat(exchange(out.chunk(2), [len(q)] * 2, ledger), dim=1)


def prefill(rank):
    # Full inputs only for constructing the test and the independent oracle.
    gen = torch.Generator().manual_seed(71)
    q = torch.randn(12, 4, 8, generator=gen)
    kv = torch.randn(16, 2, 2, 8, generator=gen)
    qpos = torch.tensor([*range(3, 10), *range(1, 6)])
    kpos = torch.tensor([*range(10), *range(6)])
    same = (torch.arange(12)[:, None] < 7) == (torch.arange(16)[None, :] < 10)
    gap = qpos[:, None] - kpos
    rows = slice(6 * rank, 6 * rank + 6)
    layout = torch.tensor([*range(0, 16, 2), *range(1, 16, 2)])
    slots = slice(8 * rank, 8 * rank + 8)
    local_q = q[rows].clone()
    local_kv = kv[rank::2].clone()
    stats = []
    for win in [16, 3, 1]:
        mask = same & (gap >= 0) & (gap < win)
        truth = dense(q, kv, mask)[rows]
        shuffled = mask[:, layout]
        ledgers = [[], [], []]
        outputs = [
            partial(local_q, copy_both(local_kv, ledgers[0]), shuffled[rows])[..., :-1],
            by_sequence(local_q, local_kv, shuffled[:, slots], ledgers[1]),
            transpose(local_q, local_kv, shuffled, ledgers[2]),
        ]
        errors = [float((x - truth).abs().max()) for x in outputs]
        assert max(errors) < 2e-6
        # Non-masked query/key pairs, including heads. Dense operations still
        # evaluate masked positions. Keep the same path order as outputs.
        useful = [
            int(mask[rows].sum()) * 4,
            int(shuffled[:, slots].sum()) * 4,
            int(mask.sum()) * 2,
        ]
        stats.append(
            dict(
                window=win,
                pairs=mask[rows].sum(-1).tolist(),
                useful=useful,
                exchanges=ledgers,
                errors=errors,
            )
        )
    # Hold A's last query fixed. Exchange two (already encoded) physical records.
    alt = kv.clone()
    alt[[0, 9]] = alt[[9, 0]]

    def compare(w):
        m = (same & (gap >= 0) & (gap < w))[6:7]
        return float((dense(q[6:7], alt, m) - dense(q[6:7], kv, m)).abs().max())

    diff = [compare(w) for w in (10, 3)]
    assert diff[0] < 1e-12 and diff[1] > 0.01
    return dict(packed=stats, swapped=diff)


def long_case(rank, n):
    gen = torch.Generator().manual_seed(53)
    q = torch.randn(1, 8, 64, generator=gen)
    kv = torch.randn(n, 1, 2, 64, generator=gen)
    x = q[:, 4 * rank : 4 * rank + 4].clone()
    local = kv[rank::2].clone()
    rows = []
    for w in (n, 5, 1, 0):
        mask = (torch.arange(n) >= n - w)[None]
        answer, z = by_head(x, local, mask[:, rank::2])
        if w:
            truth = dense(q, kv, mask)[:, rank * 4 : rank * 4 + 4]
            error = float((answer - truth).abs().max())
            assert error < 2e-6 and z.isfinite().all()
        else:
            error = None
            assert (answer == 0).all() and z.isneginf().all()
        rows.append(dict(window=w, visible=int(mask[:, rank::2].sum()), error=error))
    return dict(n=n, stored=local.nbytes, replicated=kv.nbytes, windows=rows)


def segment(rank):
    # Rows are [s, previous input, 1]. Form a transfer without the left boundary.
    xs = [2, 1, 3] if rank == 0 else [4, 5, 0]
    matrix = torch.eye(3, dtype=torch.int64)
    for x in xs:
        step = torch.tensor([[2, 1, x], [0, 0, x], [0, 0, 1]])
        matrix = step @ matrix
    parts = [torch.empty_like(matrix) for _ in range(2)]
    dist.all_gather(parts, matrix)
    boundary = parts[0][:, 2] if rank else torch.tensor([0, 0, 1])
    s, prev, _ = boundary.tolist()
    states = []
    for x in xs:
        s, prev = 2 * s + prev + x, x
        states.append(s)
    assert (matrix @ boundary).tolist() == [s, prev, 1]
    return dict(
        inputs=xs, transfer=matrix.tolist(), boundary=boundary.tolist(), states=states
    )


def worker(rank, uri, n, root):
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo", rank=rank, world_size=2, init_method=uri, timeout=timedelta(seconds=90)
    )
    try:
        r = dict(
            rank=rank,
            torch=str(torch.__version__),
            segment=segment(rank),
            **prefill(rank),
            **long_case(rank, n),
        )
        save(root / f"{rank}.json", r)
        print(r)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--length", type=int, default=32769)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    if not 5 <= a.length <= 131072:
        p.error("use 5 to 131072 positions")
    a.out.mkdir(parents=True, exist_ok=False)
    with TemporaryDirectory(dir=a.out) as tmp:
        mp.spawn(
            worker,
            ((Path(tmp) / "store").resolve().as_uri(), a.length, a.out),
            nprocs=2,
        )
