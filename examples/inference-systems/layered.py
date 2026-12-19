"""CPU execution across a boundary in the layer dimension (chapter 19).

No weights are downloaded. The second experiment adds tiny random top-2 experts
to the teaching model. Expert group counts are a resource model, never timers.
"""
from dataclasses import dataclass
from itertools import pairwise

import torch
from torch.nn import functional as F

from checks.numeric import cache_error, error
from engine.mini import MiniDecoder, build, rms_norm
from expert_cost import extra, hist, work
from partition import partition


def length(kv):
    return 0 if kv is None else kv[0].size(2)


@dataclass
class Frame:
    """One request, one contiguous segment in flight, synchronous layer writes."""
    kv: list
    next_layer: int = 0
    begin: int = 0
    x: torch.Tensor | None = None

    @property
    def valid(self):
        return tuple(map(length, self.kv))

    def enter(self, model, ids):
        if self.x is not None or not ids:
            raise ValueError("resume the existing segment first")
        self.begin = min(self.valid)
        assert max(self.valid) == self.begin
        pos = torch.arange(self.begin, self.begin + len(ids))
        self.x = model.embedding(torch.tensor(ids)) + model.position(pos)
        self.next_layer = 0

    def require(self, count):
        if not 0 <= count <= min(self.valid):
            raise ValueError("prefix not ready at every layer")

    def discard(self):
        # This example restarts the entire prompt. Its token IDs live outside.
        self.kv = [None] * len(self.kv)
        self.x = None
        self.next_layer = self.begin = 0


def attention(layer, x, past):
    h = layer.heads
    start = length(past)
    q, k, v = (a.view(1, len(x), h, -1).transpose(1, 2)
               for a in layer.qkv(rms_norm(x, layer.norm1)).chunk(3, dim=-1))
    if past is not None:
        k, v = torch.cat((past[0], k), 2), torch.cat((past[1], v), 2)
    allowed = torch.arange(k.size(2))[None, :] <= start + torch.arange(len(x))[:, None]
    a = F.scaled_dot_product_attention(q, k, v, attn_mask=allowed)
    return x + layer.proj(a.transpose(1, 2).reshape_as(x)), (k, v)


def add_experts(model, sizes):
    """Keep the decoder's attention, replace dense FFN with a small MoE."""
    for layer, n in zip(model.layers, sizes, strict=True):
        d, f = layer.gate.in_features, layer.gate.out_features
        layer.router = torch.nn.Linear(d, n, bias=False).double()
        layer.experts = torch.nn.ModuleList(
            torch.nn.ModuleList(torch.nn.Linear(i, j, bias=False).double()
                                for i, j in [(d, f), (d, f), (f, d)])
            for _ in range(n))


def expert(weights, x):
    gate, up, down = weights
    return down(F.silu(gate(x)) * up(x))


def ffn(layer, x, grouped):
    z = rms_norm(x, layer.norm2)
    if not hasattr(layer, "router"):
        return x + expert((layer.gate, layer.up, layer.down), z), []
    logits, ids = layer.router(z).topk(2, dim=-1)
    w = logits.softmax(dim=-1)
    y = torch.zeros_like(z)
    if grouped:
        for e, weights in enumerate(layer.experts):
            rows, slots = torch.where(ids == e)
            if len(rows):
                y[rows] += w[rows, slots, None] * expert(weights, z[rows])
    else:  # Serial reference has no dispatch or gather table.
        for t in range(len(z)):
            for j in range(2):
                y[t] += w[t, j] * expert(layer.experts[int(ids[t, j])], z[t])
    return x + y, ids.tolist()


def reference(model, ids):
    """Process a single request from scratch, without Frame or old KV."""
    tokens = torch.tensor([ids])
    if not hasattr(model.layers[0], "router"):
        logits, kv = model(tokens)
        return logits[0], kv, []
    x = model.embedding(tokens[0]) + model.position(torch.arange(len(ids)))
    cache, routes = [], []
    for layer in model.layers:
        x, pair = attention(layer, x, None)
        x, r = ffn(layer, x, grouped=False)
        cache.append(pair)
        routes.append(r)
    return model.head(rms_norm(x, model.norm)), cache, routes


def turn(model, frame, end, old=None):
    """Advance one prompt interval. The optional decoder advances every layer."""
    if frame.x is None or not frame.next_layer < end <= len(model.layers):
        raise ValueError("missing boundary or invalid end")
    if old is not None and (old.x is None or old.next_layer):
        raise ValueError("decoder needs a new input")
    start = frame.next_layer
    groups = []
    for i, layer in enumerate(model.layers):
        # Each request attends to its own prefix. Only the FFN joins rows.
        jobs = ([old] if old is not None else []) + ([frame] if start <= i < end else [])
        if not jobs:
            continue
        pieces = []
        for job in jobs:
            assert job.next_layer == i and length(job.kv[i]) == job.begin
            h, job.kv[i] = attention(layer, job.x, job.kv[i])
            pieces.append(h)
        joined, routes = ffn(layer, torch.cat(pieces), grouped=True)
        groups.append(work(hist(routes)).groups)
        for job, x in zip(jobs, joined.split([len(p) for p in pieces]), strict=True):
            # A view would keep the entire mixed batch alive.
            job.x = x.clone()
            job.next_layer += 1

    def finish(job):
        if job is None or job.next_layer < len(model.layers):
            return None
        scores = model.head(rms_norm(job.x, model.norm))
        job.x = None
        return scores

    return finish(frame), finish(old), groups


def validate(model, prompt, plan, old_prompt=None, discard_after=None):
    new = Frame([None] * len(model.layers))
    full, kv, _ = reference(model, prompt)
    old = None
    if old_prompt is not None:
        old_ids = old_prompt[:]
        _, old_cache, _ = reference(model, old_ids[:-1])
        old = Frame(old_cache)
    outputs, counts_by_turn, progress, diffs = [], [], [], []
    for i, (ids, end) in enumerate(plan, 1):
        if ids:
            new.enter(model, ids)
        if old:
            old.enter(model, old_ids[min(old.valid):])
        y, old_y, counts = turn(model, new, end, old)
        counts_by_turn.append(sum(counts))
        progress.append(new.valid)
        if old:
            scores, cache, _ = reference(model, old_ids)
            diffs += [error(old_y[-1], scores[-1], "decode"), cache_error(old.kv, cache)]
            old_ids.append(int(old_y[-1].argmax()))
        if y is not None:
            outputs.append(y)
        else:
            assert new.x is not None
            try:
                new.require(len(prompt))
            except ValueError:
                pass
            else:
                raise AssertionError("published an unfinished prefix")
        if discard_after == i:
            assert y is None and not outputs
            new.discard()
            assert max(new.valid) == 0 and new.x is None
    new.require(len(prompt))
    diffs += [error(torch.cat(outputs), full, "logits"), cache_error(new.kv, kv)]
    # Consume a fixed extra input. Never choose separate tokens to hide a mismatch.
    new.enter(model, [7])
    z, _, _ = turn(model, new, len(model.layers))
    scores, cache, _ = reference(model, prompt + [7])
    diffs += [error(z[-1], scores[-1], "next"), cache_error(new.kv, cache)]
    print("progress", progress, "groups/round", counts_by_turn, "max error", "%.3g" % max(diffs))
    return counts_by_turn


def optimize(model, prompt, old_prompt, rounds=3):
    # Offline planning uses a fixed decode trace for each possible round.
    n = len(model.layers)
    new = list(map(hist, reference(model, prompt)[2]))
    old_ids, delta, base = old_prompt[:], [], []
    for g in range(rounds):
        scores, _, routes = reference(model, old_ids)
        old = [hist([r[-1]]) for r in routes]
        base.append(sum(map(len, old)))
        delta.append([extra(d, p).groups for d, p in zip(old, new, strict=True)])
        old_ids.append(int(scores[-1].argmax()))
    print("decode groups", base, "increments", delta)

    def cost(g, k, j):
        return base[g - 1] + sum(delta[g - 1][k:j])

    best, cuts = partition(n, rounds, cost)
    assert best == partition(n, rounds, cost, brute=True)[0]
    print("minimax groups", best, "ends", cuts)
    actual = validate(model, prompt, [(prompt if i == 0 else [], j)
                                     for i, j in enumerate(cuts)], old_prompt)
    assert actual == [cost(g, a, b) for g, (a, b) in
                      enumerate(pairwise((0,) + cuts), 1)]
    return cuts


@torch.no_grad()
def main():
    model = build()
    ids, old = [3, 1, 4, 1, 5, 9], [2, 5, 7]
    print("two dense layers")
    validate(model, ids, [(ids, 2)])
    validate(model, ids, [(ids[:3], 2), (ids[3:], 2)], old)
    validate(model, ids, [(ids, 1), ([], 2)], old)
    validate(model, ids, [(ids, 1), (ids, 2)], old, discard_after=1)

    print("six sparse layers")
    torch.manual_seed(17)
    model = MiniDecoder(layers=6).double().eval()
    add_experts(model, (4, 4, 8, 16, 4, 4))
    prompt = ids * 8
    validate(model, prompt, [(prompt[i:i + 16], 6) for i in (0, 16, 32)], old)
    validate(model, prompt, [(prompt, 2), ([], 4), ([], 6)], old)
    optimize(model, prompt, old)


if __name__ == "__main__":
    main()
