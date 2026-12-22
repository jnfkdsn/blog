"""One request at a time, five real stores. Offline weights and unmodified LongBench zip."""

import argparse
import json
from pathlib import Path
import sys
import time
from types import SimpleNamespace

import torch
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from history import PAGE, bounds, choose, encode, leading, quota, rows
from prompts import LIMIT, cases, score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from engine.qwen3 import Forward, fill
from measure import MIB, load

METHODS = ("full", "two", "four", "select", "tail")
FORCED = "Paragraph 12."
STOP = (151645, 151643)


def dense(net, ids):
    c = net.config
    length = len(ids) - 1
    storage = [
        net.model.embed_tokens.weight.new_empty(
            2, 1, c.num_key_value_heads, length + LIMIT, c.head_dim
        )
        for _ in range(c.num_hidden_layers)
    ]
    g = SimpleNamespace(
        ids=torch.tensor([ids + [0] * (LIMIT - 1)], device="cuda"), store=storage
    )
    fill(net, g, length, 512)
    return g


class Layer:
    """Convert after dense prefill. Only one representation of each layer survives."""

    def __init__(self, data, length, method):
        self.n = leading(length)
        self.method = method
        self.extrema = ()
        self.packed = ()
        self.start = 0
        if method in ("two", "four"):
            bits = 2 if method == "two" else 4
            self.packed = tuple(
                encode(x[:, :self.n], bits, channel=(i == 0))
                for i, x in enumerate(data)
            )
            self.start = self.n
        if method == "tail":
            self.start = self.n - quota(self.n) * PAGE
        if method == "select":
            self.extrema = bounds(data[0, :, :self.n])
        # Copy shortened views. A slice alone would keep the discarded storage alive.
        self.buffer = data[:, :, self.start:].contiguous() if self.start else data

    def tensors(self):
        yield self.buffer
        yield from self.extrema
        for block in self.packed:
            yield from block.tensors()

    def read(self, pos, query, key, value):
        end = pos - self.start
        self.buffer[0, :, end].copy_(key[0])
        self.buffer[1, :, end].copy_(value[0])
        current = self.buffer[:, :, :end+1]
        if self.packed:
            older = torch.stack([part.decode(current.dtype) for part in self.packed])
            current = torch.cat((older, current), 2)
        if self.extrema:
            h, d = current.shape[1], current.shape[-1]
            pages = choose(query.reshape(h, -1, d), self.extrema, quota(self.n))
            take = rows(pages)[None, :, :, None].expand(2, -1, -1, d)
            current = torch.cat((current.gather(2, take), current[:, :, self.n:]), 2)
        return current.unbind()


def attend(q, k, v):
    y = F.scaled_dot_product_attention(
        q[:, :, None], k[None], v[None], enable_gqa=True
    )
    return y.reshape(1, -1)


def step(net, g, pos):
    def read(i, q, k, v):
        keys, vals = g.store[i].read(pos, q, k, v)
        return attend(q, keys, vals)
    return Forward([(g, pos, pos + 1)], paged=read)(net)[0]


def now():
    torch.cuda.synchronize()
    return time.perf_counter()


def live_bytes(g):
    return sum(t.untyped_storage().nbytes() for layer in g.store for t in layer.tensors())


def run(net, tok, ids, answers, method, forced):
    length = len(ids) - 1
    base = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    start = now()
    g = dense(net, ids)
    pref = now()
    for i in range(len(g.store)):
        mode = "full" if i < 2 and method in ("tail", "select") else method
        g.store[i] = Layer(g.store[i][:, 0], length, mode)
    ready = now()
    mem = torch.cuda.memory_allocated() - base
    logits = step(net, g, length)
    first = int(logits.argmax())
    finish = now()
    peak = torch.cuda.max_memory_allocated() - base
    assert mem >= live_bytes(g)
    # Caching allocator blocks can be larger than tensor storages (and the first
    # warm-up initializes a BLAS workspace). Check live storages directly.
    tensors = [t for layer in g.store for t in layer.tensors()]
    assert all(t.untyped_storage().nbytes() == t.nbytes for t in tensors)
    assert len({t.untyped_storage().data_ptr() for t in tensors}) == len(tensors)

    # Measure identical inputs on every path. Outside the timer, save probabilities.
    g.ids[0, length + 1:length + 1 + len(forced)] = torch.tensor(forced, device="cuda")
    t = now()
    scores = [step(net, g, length+i) for i in range(1, len(forced)+1)]
    elapsed = now() - t
    dist = torch.stack([logits, *scores]).float().softmax(-1).cpu()
    assert torch.isfinite(dist).all()
    # The prefix and row length are unchanged. Overwrite the forced suffix one
    # row at a time. No stale future row is visible to Layer.read.
    predicted = [first]
    while predicted[-1] not in STOP and len(predicted) < LIMIT:
        pos = length + len(predicted)
        g.ids[0, pos] = predicted[-1]
        predicted.append(int(step(net, g, pos).argmax()))
    response = tok.decode(predicted, skip_special_tokens=True)
    return dict(
        method=method, stored=live_bytes(g), allocated=mem, first_peak=peak,
        prefill_ms=1000*(pref-start), convert_ms=1000*(ready-pref),
        first_ms=1000*(finish-start), forced_ms=1000*elapsed/len(forced),
        forced_top=dist.argmax(-1).tolist(), generated=len(predicted),
        stopped=predicted[-1] in STOP, **score(response, answers),
    ), dist, predicted


def distance(p, q):
    return ((p-q).abs().sum(-1)*0.5).tolist()


def task(net, tok, i, ids, ans, order, forced):
    torch.cuda.empty_cache()
    length = len(ids)-1
    free = torch.cuda.mem_get_info()[0]
    need = 112 * 1024 * (length + LIMIT)
    if need + 1024 * MIB > free:
        return dict(index=i, length=len(ids), skipped=True, free=free, dense=need)
    logs = {}
    for name in order:
        logs[name] = run(net, tok, ids, ans, name, forced)
    _, ref, greedy = logs["full"]
    for entry, dist, path in logs.values():
        entry["tv"] = distance(ref, dist)
        entry["first_difference"] = next(
            (j for j, (one, two) in enumerate(zip(greedy, path), 1) if one != two), None
        )
    return dict(index=i, length=len(ids), free=free, encoded=leading(length),
                selected_pages=quota(leading(length)), results=[e for e, _, _ in logs.values()])


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("archive", type=Path)
    p.add_argument("--limit", type=int, default=12)
    args = p.parse_args()
    net, _, meta = load(args.model)
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    forced = tok.encode(FORCED, add_special_tokens=False)
    assert 0 < len(forced) < LIMIT
    del meta["text"], meta["tokens"]
    print(json.dumps(dict(model=meta, forced=forced)), flush=True)
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        for j, (i, ids, answers) in enumerate(cases(tok, args.archive)):
            if j >= args.limit:
                break
            if j == 0:
                for m in METHODS:
                    run(net, tok, ids[:1025], answers, m, forced)
                torch.cuda.empty_cache()
            shift = j % len(METHODS)
            record = task(net, tok, i, ids, answers, METHODS[shift:]+METHODS[:shift], forced)
            print(json.dumps(record, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
