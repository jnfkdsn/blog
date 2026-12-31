"""One local answer and log normalizer per (query, head), using natural logs."""

import math
import torch
import torch.distributed as dist


def normalize(logs, axis):
    """Finite log weights or -inf. Keep the denominator in relative units."""
    m = logs.amax(axis, keepdim=True)
    empty = m.isneginf()
    raw = (logs - m.masked_fill(empty, 0.0)).exp()
    total = raw.sum(axis, keepdim=True).masked_fill(empty, 1.0)
    return raw / total, (m + total.log()).squeeze(axis)


def partial(q, kv, mask):
    """[T,Hq,d], [S,Hkv,2,d], [T,S]. The last local item is log Z."""
    t, h, d = q.shape
    s, g, _, _ = kv.shape
    assert mask.shape == (t, s) and h % g == 0
    empty = q.new_zeros(t, h, d + 1)
    empty[..., -1] = -torch.inf
    if s == 0:
        return empty
    k, v = kv.unbind(2)
    scores = torch.einsum("tgud,sgd->tgus", q.reshape(t, g, h // g, d), k) / math.sqrt(
        d
    )
    scores = scores.masked_fill(~mask[:, None, None, :], -torch.inf)
    prob, lse = normalize(scores, -1)
    out = torch.einsum("tgus,sgd->tgud", prob, v)
    return torch.cat((out, lse[..., None]), -1).reshape(t, h, d + 1)


def merge(parts):
    """Combine [sources,T,heads,d+1]. All-masked rows return zero and -inf."""
    logs = parts[..., -1]
    weight, z = normalize(logs, 0)
    return (parts[..., :-1] * weight[..., None]).sum(0), z


def exchange(blocks, recv_rows, ledger=None):
    """AllToAll of two tensors with unequal first dimensions, in source order."""
    data = torch.cat(blocks)
    result = data.new_empty(sum(recv_rows), *data.shape[1:])
    if ledger is not None:
        # Only the nonlocal slice crosses ranks. Both buffers include the local slice.
        remote = 1 - dist.get_rank()
        ledger.append([blocks[remote].nbytes, data.nbytes, result.nbytes])
    dist.all_to_all_single(result, data, recv_rows, list(map(len, blocks)))
    return result.split(recv_rows)


def by_head(q_local, kv, mask, record=None):
    """AllGather Q, return normalized fragments to the owner of each query head."""
    q = [torch.empty_like(q_local) for _ in range(2)]
    dist.all_gather(q, q_local.contiguous())
    local = partial(torch.cat(q, 1), kv, mask)
    ledger = []
    recv = exchange(local.chunk(2, 1), [len(q_local)] * 2, ledger)
    if record is not None:
        # Two ranks. Each sends one copy of its Q to the other rank.
        record.update(query=q_local.nbytes, answer=ledger[0][0])
    return merge(torch.stack(recv))


if __name__ == "__main__":
    # Two identical, one-key shards with value 1. The merged value should be 1.
    for score in (0, 1024, 2**24):
        x = torch.full((2,), score, dtype=torch.float32)
        naive = (x - x.logsumexp(0)).exp().sum()
        stable, lse = normalize(x, 0)
        assert stable.tolist() == [0.5, 0.5]
        print(
            "score",
            score,
            "LSE",
            lse.item(),
            "via rounded LSE",
            naive.item(),
            "relative",
            stable.sum().item(),
        )
