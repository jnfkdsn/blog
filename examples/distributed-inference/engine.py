"""Two CPU ranks, one sequence. No dense oracle, no model server."""

import math

import torch
import torch.distributed as dist
import torch.nn.functional as F

from weights import interval


def rms(x, w):
    return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-6) * w


def rotate(q, pos, theta):
    d = q.shape[-1]
    freq = 1.0 / (theta ** (torch.arange(0, d, 2).float() / d))
    angle = (pos[:, None] * freq).repeat(1, 2)[:, None, :]
    left, right = q.chunk(2, dim=-1)
    return q * angle.cos() + torch.cat((-right, left), dim=-1) * angle.sin()


def attend(q, history, pos):
    k, v = history.unbind(2)
    ratio = q.size(1) // k.size(1)
    keys = k.repeat_interleave(ratio, dim=1)
    values = v.repeat_interleave(ratio, dim=1)
    score = torch.einsum("thd,shd->hts", q, keys) / math.sqrt(q.size(-1))
    unseen = torch.arange(len(k))[None, :] > pos[:, None]
    probs = score.masked_fill(unseen, -torch.inf).softmax(-1)
    return torch.einsum("hts,shd->thd", probs, values).flatten(1)


def elect(logits, start):
    if not torch.isfinite(logits).all():
        raise ValueError("nonfinite logits")
    best, index = logits.max(0)
    # All token IDs in these models are exactly representable in FP64.
    pair = torch.tensor([best.item(), start + index.item()], dtype=torch.float64)
    group = [torch.empty_like(pair) for _ in range(2)]
    dist.all_gather(group, pair)
    candidates = [(float(row[0]), int(row[1])) for row in group]
    winner = max(candidates, key=lambda x: (x[0], -x[1]))[1]
    return winner, candidates


class ReplicaShard:
    def __init__(self, c, weights, rank, fault, reduce=None, last_only=False):
        self.last_only = last_only
        self.reduce = reduce
        self.c, self.w, self.rank, self.fault = c, weights, rank, fault
        self.cache = [None] * c.layers
        self.offset = 0
        self.partition = None  # Optional position-sharded attention after handoff.

    def step(self, ids, audit=False):
        c = self.c
        table = self.w["embed_tokens"]
        lo, hi = interval(c.vocab, self.rank)
        pos = self.offset + torch.arange(len(ids))
        local = (ids - lo).clamp(0, hi - lo - 1)
        part = table[local].masked_fill(((ids < lo) | (ids >= hi))[:, None], 0.0)
        trace = {}
        count = 0
        cat_bytes = 0

        messages = sent = total_bytes = 0

        def merge(y):
            nonlocal count, messages, sent, total_bytes
            total_bytes += y.nbytes
            count += 1
            if self.reduce is None:
                dist.all_reduce(y)
            else:
                calls, size = self.reduce(y)
                messages += calls
                sent += size
            return y

        x = merge(part)
        if audit:
            trace["embedding"] = x
        example = {}
        for layer in range(c.layers):

            def w(name):
                return self.w[f"layers.{layer}." + name]

            a = rms(x, w("input_layernorm"))

            def heads(rows, label):
                return F.linear(rows, w("self_attn." + label + "_proj")).reshape(
                    len(rows), -1, c.dim
                )

            # K and V survive into later steps. Only the last layer can omit
            # earlier queries, their residuals and the associated FFN rows.
            last = self.last_only and layer == c.layers - 1
            query, at = (a[-1:], pos[-1:]) if last else (a, pos)
            q = rotate(rms(heads(query, "q"), w("self_attn.q_norm")), at, c.theta)
            k = rotate(rms(heads(a, "k"), w("self_attn.k_norm")), pos, c.theta)
            new = torch.stack((k, heads(a, "v")), dim=2)
            if self.partition is None:
                history = self.cache[layer]
                if history is not None:
                    assert len(history) == self.offset
                    joined = torch.cat((history, new))
                    # Live payload of ONE layer's cat operands and result.
                    cat_bytes = max(
                        cat_bytes, history.nbytes + new.nbytes + joined.nbytes
                    )
                    new = joined
                self.cache[layer] = new
                out = attend(q, new, at)
            else:
                out, self.cache[layer] = self.partition.append(layer, q, new, pos)
            if last:
                x = x[-1:]
            y = F.linear(out, w("self_attn.o_proj"))
            x = x + merge(y)
            if audit:
                trace[f"attn{layer}"] = x
            u = rms(x, w("post_attention_layernorm"))
            gate = F.silu(F.linear(u, w("mlp.gate_proj")))
            z = gate * F.linear(u, w("mlp.up_proj"))
            partial = F.linear(z, w("mlp.down_proj"))
            if not layer and c.width <= 8:
                example = dict(
                    z=z[-1].tolist(),
                    partial=partial[-1].tolist(),
                    residual=x[-1].tolist(),
                )
            if not layer and self.fault == "residual":
                x = merge(x + partial)
            elif not layer and self.fault == "skip":
                x = x + partial
            else:
                x = x + merge(partial)
            if audit:
                trace[f"out{layer}"] = x
            if example and not layer:
                example["result"] = x[-1].tolist()

        logits = F.linear(rms(x[-1], self.w["norm"]), table)
        winner, candidates = elect(logits, lo)
        if self.fault == "heads" and not self.offset and self.rank == 1:
            # Corrupt only the saved prompt; do not touch this step's output.
            self.cache[0] = self.cache[0].flip(1)
        self.offset += len(ids)
        if audit:
            trace["logits"] = logits
            for layer, kv in enumerate(self.cache):
                trace[f"kv{layer}"] = kv
        report = dict(
            rows=len(ids),
            length=self.offset,
            token=winner,
            candidates=candidates,
            sum_calls=count,
            one_cat_bytes=cat_bytes,
            sum_input_bytes=total_bytes,
            kv_bytes=sum(t.numel() * t.element_size() for t in self.cache),
        )
        if self.reduce:
            report.update(ring_messages=messages, ring_bytes=sent)
        if example:
            report["first_down"] = example
        return report, trace
