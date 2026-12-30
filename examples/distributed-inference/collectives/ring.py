"""In-place, sum only. One CPU/Gloo group with no other P2P traffic."""

import torch
import torch.distributed as dist


def ring_sum(x, trace=None):
    """Return (number of outgoing messages, payload bytes) on this rank."""
    p, rank = dist.get_world_size(), dist.get_rank()
    assert x.device.type == "cpu" and x.numel() > 0 and p > 1
    w = (x.numel() + p - 1) // p
    blocks = x.new_zeros((p, w))
    blocks.view(-1)[: x.numel()].copy_(x.reshape(-1))
    prev, nxt = (rank - 1) % p, (rank + 1) % p
    incoming = torch.empty_like(blocks[0])
    sent = calls = 0

    # First send block r-1, so that the last contribution to r comes from r.
    for phase, first in (("sum", rank - 1), ("copy", rank)):
        for hop in range(p - 1):
            src = (first - hop) % p
            dst = (src - 1) % p
            tag = calls
            rx = dist.irecv(incoming, prev, tag=tag)
            tx = dist.isend(blocks[src], nxt, tag=tag)
            rx.wait()
            tx.wait()
            calls += 1
            sent += w * x.element_size()
            if phase == "sum":
                blocks[dst].add_(incoming)
            else:
                blocks[dst].copy_(incoming)
            if trace is not None:
                trace.append(
                    dict(
                        phase=phase,
                        hop=hop,
                        src=src,
                        dst=dst,
                        outgoing=blocks[src].tolist(),
                        incoming=incoming.tolist(),
                        after=blocks[dst].tolist(),
                    )
                )
    x.copy_(blocks.view(-1)[: x.numel()].view_as(x))
    return calls, sent
