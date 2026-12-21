"""A small CPU CED. Positions are absolute, window rows are in chronological order.
All 40 blocks are present. See README.md for changes to widths, routing and arithmetic.
"""
from dataclasses import dataclass, field
import math

import torch
import torch.nn.functional as F

SOURCES = (2, 8, 14, 20)
INDEXERS = SOURCES + (24, 28, 32, 36)
MEMORIES = (1, 14)
ALPHABET = '下雨雪了大天止始'
D, HEADS, WIDTH = 16, 2, 8
EPS = 1e-6


@dataclass(frozen=True)
class Limits:
    window: int = 4
    top: int = 3
    block: int = 2
    budget: int = 4


PUBLISHED = Limits(128, 512, 8, 2048)


@dataclass
class Store:
    window: torch.Tensor | None = None
    main: torch.Tensor | None = None
    key: torch.Tensor | None = None
    partial: tuple | None = None  # (projected value, gate logit), not yet pooled


@dataclass
class Prefix:
    length: int = 0
    recent: list = field(default_factory=list)
    layers: list = field(default_factory=lambda: [Store() for _ in range(40)])


def rms(x):
    return x * (x.square().mean(-1, keepdim=True) + 1e-20).rsqrt()


def rotate(x, pos):
    # Two complex pairs at the end of each head. Use fixed frequencies in this small model.
    angles = pos[:, None] * x.new_tensor([1., .07])
    while angles.ndim < x.ndim:
        angles = angles.unsqueeze(1)
    a, b = x[..., -4::2], x[..., -3::2]
    c, s = angles.cos(), angles.sin()
    tail = torch.stack((a*c - b*s, a*s + b*c), -1).flatten(-2)
    return torch.cat((x[..., :-4], tail), -1)


def extend(old, new):
    return new if old is None else torch.cat((old, new))


def publish(store, x, pos, w, ratio):
    z = x @ w.value
    if ratio == 2:
        g = x @ w.gate
        assert (store.partial is not None) == (int(pos[0]) % 2 == 1)
        if store.partial is not None:
            a, b = store.partial
            z, g = extend(a, z), extend(b, g)
        store.partial = (z[-1:].clone(), g[-1:].clone()) if len(z) % 2 else None
        n = len(z) // 2
        z = (z[:2*n].view(n, 2, WIDTH) * g[:2*n].view(n, 2, WIDTH).softmax(1)).sum(1)
    z = rms(z)
    start = 0 if store.main is None else len(store.main)
    times = ratio * torch.arange(start, start + len(z))
    store.key = extend(store.key, rotate(rms(z @ w.index_k), times))
    store.main = extend(store.main, rotate(z, times))


def candidates(score, lengths, limits):
    """score[row,j] already excludes unfinished and future groups."""
    b = limits.block
    pooled = F.pad(score, (0, -score.size(1) % b), value=-torch.inf)
    pooled = pooled.view(len(score), -1, b).amax(-1)
    pooled.scatter_(1, ((lengths - 1) // b)[:, None], torch.inf)
    blocks = pooled.argsort(descending=True, stable=True)[:, :limits.budget]
    top = pooled.gather(1, blocks)
    keep = torch.zeros_like(pooled, dtype=torch.bool).scatter_(1, blocks, top > -torch.inf)
    return keep.repeat_interleave(b, 1)[:, :score.size(1)]


def choose(score, k):
    """Resolve equal scores by smaller absolute index, regardless of padded width."""
    idx = score.argsort(descending=True, stable=True)[:, :k]
    best = score.gather(1, idx)
    return torch.where(best.isfinite(), idx, -1).sort(-1).values


@dataclass
class Shared:
    source: int = -1
    indexer: int = -1
    pool: torch.Tensor | None = None
    selected: torch.Tensor | None = None


def attend(x, pos, i, w, prefix, shared, limits, replay, trace=None):
    # Keep just the per-layer window between calls. No circular buffer addresses here.
    cache = prefix.layers[i]
    win = extend(cache.window, rotate(rms(x @ w.local), pos))
    cache.window = win[-limits.window:].clone()
    end = torch.arange(len(win) - len(x), len(win))
    local = end[:, None] + torch.arange(1-limits.window, 1)
    qr = rms(x @ w.down)
    q = rotate((qr @ w.up).view(len(x), HEADS, WIDTH), pos)
    idx, bank = local, win
    if i >= 2:
        ratio = 2 if i < 20 else 1
        if i in SOURCES:
            shared.source = i
            if not replay:  # the decoder replay reads a frozen global bank
                publish(cache, x, pos, w, ratio)
        source = prefix.layers[shared.source]
        if i in INDEXERS:
            shared.indexer = i
            iq = rotate((qr @ w.index_q).view(len(x), 2, 4), pos)
            sim = (iq @ source.key.T).relu()
            score = ((x @ w.mix)[:, :, None] * sim).sum(1) / math.sqrt(8)
            lengths = (pos + 1) // ratio
            score.masked_fill_(torch.arange(len(source.key)) >= lengths[:, None], -torch.inf)
            if i == 20:
                shared.pool = candidates(score, lengths, limits)
            elif i > 20:
                score.masked_fill_(~shared.pool, -torch.inf)
            shared.selected = choose(score, limits.top)
        chosen = shared.selected
        idx = torch.cat((local, torch.where(chosen < 0, -1, len(win) + chosen)), 1)
        bank = torch.cat((win, source.main))
    # The extra sink logit takes part in the denominator; its value is zero.
    def read(qh, slots):
        kv = bank[slots.clamp_min(0)]
        z = qh @ kv.transpose(1, 2) / math.sqrt(WIDTH)
        z.masked_fill_(slots[:, None] < 0, -torch.inf)
        attn = torch.cat((z, w.sink.expand(len(z), HEADS, 1)), 2).softmax(2)
        if trace is not None:
            # Overwrite per chunk, keeping only the final query of this layer.
            trace["read", i] = attn[-1].clone()
        return attn[:, :, :-1] @ kv
    outputs = [read(h, s) for h, s in zip(q.split(64), idx.split(64))]
    o = rotate(torch.cat(outputs), -pos)
    groups = torch.einsum('thd,hdr->thr', o, w.out1)
    return groups.flatten(1) @ w.out2


def mix_coeff(x, weight):
    z = rms(x.flatten(1)) @ weight
    a = z[:, :4].sigmoid() + EPS
    b = 2 * z[:, 4:8].sigmoid()
    c = z[:, 8:].view(-1, 4, 4).softmax(-1) + EPS
    for step in range(20):
        if step:
            c = c / (c.sum(-1, keepdim=True) + EPS)
        c = c / (c.sum(-2, keepdim=True) + EPS)
    return a, b, c


def collapse(x, a):
    return rms((x * a.unsqueeze(-1)).sum(1))


def experts(x, w):
    scores = F.softplus(x @ w.route).sqrt()
    ids = (scores + w.bias).topk(2).indices
    chosen = scores.gather(1, ids)
    weight = 1.5 * chosen / chosen.sum(1, keepdim=True)
    # Evaluate all tiny experts, then gather. Last one is shared.
    g = torch.einsum('td,edr->ter', x, w.g)
    u = torch.einsum('td,edr->ter', x, w.u)
    y = torch.einsum('ter,erd->ted', F.silu(g.clamp(max=10)) * u.clamp(-10, 10), w.o)
    routed = y[torch.arange(len(x))[:, None], ids]
    return y[:, -1] + (routed * weight[:, :, None]).sum(1), ids, weight


def memory(x, words, w):
    # Tiny disjoint tables, one per n-gram order. 8 is padding.
    four = torch.tensor(([8] * (len(x)+3-len(words))) + words).unfold(0, 4, 1)
    rows = []
    for n in (2, 3, 4):
        code = (four[:, -n:] * (9 ** torch.arange(n))).sum(-1)
        rows.append(w.tables[n-2, code % 41])
    kv = torch.cat(rows, 1) @ w.memory
    key, value = kv[:, :4*D].view(-1, 4, D), kv[:, 4*D:]
    s = (rms(x) * rms(key)).sum(-1) / math.sqrt(D)
    gate = torch.copysign(s.abs().clamp_min(EPS).sqrt(), s).sigmoid()
    return x + gate[..., None] * value[:, None]


class Block:
    def __init__(self, rand, i):
        self.attn = rand(4*D, 24) * .45
        self.ffn = rand(4*D, 24) * .45
        self.local = rand(D, WIDTH)
        self.down, self.up = rand(D, 8), rand(8, 2*WIDTH)
        self.sink = rand(2, 1)
        self.out1, self.out2 = rand(2, WIDTH, 6), rand(12, D) * .21
        self.route, self.bias = rand(D, 8), rand(1, 8) * .06
        self.g, self.u, self.o = rand(9, D, 12), rand(9, D, 12), rand(9, 12, D) * .125
        if i in MEMORIES:
            self.tables, self.memory = rand(3, 41, 4) * 5, rand(12, 5*D)
        if i in SOURCES:
            self.value, self.index_k = rand(D, WIDTH), rand(WIDTH, 4)
            if i < 20:
                self.gate = rand(D, WIDTH)
        if i in INDEXERS:
            self.index_q, self.mix = rand(8, 8), rand(D, 2)


class Model:
    def __init__(self, limits=Limits(), seed=476):
        self.limits = limits
        gen = torch.Generator().manual_seed(seed)
        def rand(*shape):
            return torch.randn(*shape, generator=gen, dtype=torch.float64) / math.sqrt(shape[-2])
        self.embedding = rand(8, D) * math.sqrt(8)
        self.blocks = [Block(rand, i) for i in range(40)]
        self.head = rand(D, 7)

    def forward(self, text, prefix=None, *, tail=None, trace=None, same_stage=False):
        """Mutates prefix. tail=(X20, a19) reprocesses only the decoder, keeping global KV."""
        p = Prefix() if prefix is None else prefix
        shared = Shared()
        if tail is None:
            ids = [ALPHABET.index(c) for c in text]
            pos = torch.arange(p.length, p.length + len(ids))
            x = self.embedding[ids, None].repeat(1, 4, 1)
            a = x.new_zeros(len(x), 4)
            a[:, 0] = 1.
            words = p.recent + ids
            p.recent = words[-3:]
            p.length += len(ids)
            first = 0
        else:
            x, a = tail
            pos = torch.arange(p.length - len(x), p.length)
            first = 20
            for state in p.layers[first:]:
                state.window = None
        for i in range(first, 40):
            w = self.blocks[i]
            if i in MEMORIES:
                x = memory(x, words, w)
            if trace is not None and i == 20:
                trace['boundary'] = x, a
            for stage, matrix in enumerate((w.attn, w.ffn)):
                next_a, post, comb = mix_coeff(x, matrix)
                z = collapse(x, next_a if same_stage else a)
                if stage == 0:
                    update = attend(z, pos, i, w, p, shared, self.limits, tail is not None, trace)
                else:
                    update, expert_ids, weights = experts(z, w)
                x = comb.transpose(1, 2) @ x + post[..., None] * update[:, None]
                a = next_a
            if trace is not None:
                trace[i] = (shared.source, shared.indexer, shared.selected, expert_ids, weights, x)
        return collapse(x, a) @ self.head, p
