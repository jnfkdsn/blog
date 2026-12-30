"""One stage of a pre-norm decoder. Sequence shards at both PP boundaries."""

import torch
import torch.distributed as dist
import torch.nn.functional as F

from engine import attend, rms, rotate
from weights import interval, load


class Stage:
    def __init__(self, c, path, stage, lane, tp):
        half = c.layers // 2
        self.layers = range(stage * half, (stage + 1) * half)
        self.w, _ = load(path, lane, None, layers=self.layers)
        if stage == 0:
            del self.w["norm"]  # only the last stage runs the final norm
        self.c, self.lane, self.tp = c, lane, tp
        self.lo, self.hi = interval(c.vocab, lane)
        self.trace = {}

    def reset(self):
        self.calls = []
        self.hist = {i: {} for i in self.layers}

    def trim(self, keys):
        for bank in self.hist.values():
            for req, pos in keys:
                assert len(bank[req]) == pos + 1
                bank[req] = bank[req][:pos].clone()

    def scatter(self, contribution):
        n, h = contribution.shape
        assert n % 2 == 0
        part = contribution.new_empty(n // 2, h)
        self.calls.append("RS")
        dist.reduce_scatter_single(part, contribution.contiguous(), group=self.tp)
        return part

    def normalized(self, shard, scale):
        local = rms(shard, scale)
        rows = local.new_empty(2 * len(local), local.size(-1))
        self.calls.append("AG")
        dist.all_gather_single(rows, local.contiguous(), group=self.tp)
        return rows

    def embed(self, ids):
        local = (ids - self.lo).clamp(0, self.hi - self.lo - 1)
        part = self.w["embed_tokens"][local]
        part[(ids < self.lo) | (ids >= self.hi)] = 0
        return self.scatter(part)

    def attention(self, x, layer, spans, w):
        qkv = [
            F.linear(x, w("self_attn." + k + "_proj")).view(len(x), -1, self.c.dim)
            for k in "qkv"
        ]
        bank = self.hist[layer]
        out = []
        for req, start, sl in spans:
            q, k, v = [t[sl] for t in qkv]
            pos = start + torch.arange(len(q))
            q = rotate(rms(q, w("self_attn.q_norm")), pos, self.c.theta)
            k = rotate(rms(k, w("self_attn.k_norm")), pos, self.c.theta)
            new = torch.stack((k, v), dim=2)
            prev = bank.get(req, ())
            assert len(prev) == start
            bank[req] = torch.cat((prev, new)) if start else new
            self.trace[f"kv{layer}.{req}"] = new[-1].clone()
            out.append(attend(q, bank[req], pos))
        return F.linear(torch.cat(out), w("self_attn.o_proj"))

    def forward(self, shard, spans, corrupt):
        self.trace = {}
        for i in self.layers:

            def weight(key):
                return self.w[f"layers.{i}." + key]

            a = self.normalized(shard, weight("input_layernorm"))
            shard = shard + self.scatter(self.attention(a, i, spans, weight))
            self.trace[f"attn{i}"] = shard.clone()
            b = self.normalized(shard, weight("post_attention_layernorm"))
            gate = F.silu(F.linear(b, weight("mlp.gate_proj")))
            part = F.linear(
                gate * F.linear(b, weight("mlp.up_proj")), weight("mlp.down_proj")
            )
            if corrupt and i == self.c.layers // 2 - 1 and self.lane == 1:
                assert len(part) == 2
                part = part.flip(0)  # only these two contributions enter the wrong sums
            shard = shard + self.scatter(part)
            self.trace[f"out{i}"] = shard.clone()
        return shard

    def choose(self, shard):
        rows = self.normalized(shard, self.w["norm"])
        z = F.linear(rows, self.w["embed_tokens"])
        self.trace["scores"] = z
        assert torch.isfinite(z).all()
        score, idx = z.max(dim=1)
        best = score.clone()
        self.calls.append("MAX")
        dist.all_reduce(best, dist.ReduceOp.MAX, group=self.tp)
        token = torch.where(score == best, idx + self.lo, self.c.vocab)
        self.calls.append("MIN")
        dist.all_reduce(token, dist.ReduceOp.MIN, group=self.tp)
        return token
