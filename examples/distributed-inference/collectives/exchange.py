"""Four CPU ranks. Data messages carry identities so we can check their destinations."""

import torch
import torch.distributed as dist

from ring import ring_sum

# Rows from each source (outer list), grouped by target rank (inner list).
COUNTS = [[1, 2, 0, 0], [0, 1, 3, 0], [0, 0, 0, 0], [1, 0, 1, 0]]


def dispatch(rank):
    send = torch.tensor(COUNTS[rank], dtype=torch.int64)
    receive = torch.empty_like(send)
    dist.all_to_all_single(receive, send)
    assert receive.tolist() == [row[rank] for row in COUNTS]
    messages = [[rank, to, k] for to, n in enumerate(send.tolist()) for k in range(n)]
    x = torch.tensor(messages, dtype=torch.int64).reshape(-1, 3)
    y = x.new_empty((int(receive.sum()), 3))
    dist.all_to_all_single(y, x, receive.tolist(), send.tolist())
    assert y.tolist() == [
        [frm, rank, k] for frm, row in enumerate(COUNTS) for k in range(row[rank])
    ]
    return dict(send=send.tolist(), receive=receive.tolist(), rows=y.tolist())


def compare(rank, n):
    # At coordinate j, rank r contributes (j+1)*5**r. Divide out j+1
    # to see the list of participating ranks as base-five digits.
    x = torch.arange(1, n + 1, dtype=torch.int64) * (5**rank)
    original = x.clone()
    trace = []
    count, sent = ring_sum(x, trace)
    ref = original.clone()
    dist.all_reduce(ref)
    assert torch.equal(x, ref)
    return dict(
        n=n,
        input=original.tolist(),
        steps=trace,
        output=x.tolist(),
        native=ref.tolist(),
        calls=count,
        sent=sent,
    )


def run(r):
    return dict(exchange=dispatch(r), ring=[compare(r, n) for n in (8, 10, 1)])
