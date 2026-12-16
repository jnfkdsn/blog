"""Two tiny layers. Share the weights, keep the attention histories separate."""

from pathlib import Path
import sys

import torch
from torch.nn import functional as F

from .rows import layout
from checks.numeric import cache_error, error

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "shared" / "models"))
from mini_decoder import MiniDecoder, rms_norm


def build():
    torch.manual_seed(17)
    torch.set_num_threads(1)
    return MiniDecoder().double().eval()


def packed(model, plan, past, *, leak=False):
    spec = layout(plan)
    ids = torch.tensor([t for _, _, t in plan["rows"]])
    pos = torch.tensor([p for _, p, _ in plan["rows"]])
    mask = torch.tensor(spec["mask"], dtype=torch.bool)
    names = list(dict.fromkeys(r for r, _, _ in plan["rows"]))
    offsets = spec["q_offsets"]
    updated = {r: [] for r in names}
    x = model.embedding(ids) + model.position(pos)
    for depth, layer in enumerate(model.layers):
        # The linear maps operate on all new rows together.
        q, k, v = [
            z.view(len(ids), layer.heads, -1).transpose(0, 1)
            for z in layer.qkv(rms_norm(x, layer.norm1)).chunk(3, -1)
        ]
        keys, values = [], []
        for i, name in enumerate(names):
            cut = slice(offsets[i], offsets[i + 1])
            ki, vi = k[:, cut].clone(), v[:, cut].clone()
            if name in past:
                old_k, old_v = past[name][depth]
                ki = torch.cat((old_k[0], ki), 1)
                vi = torch.cat((old_v[0], vi), 1)
            updated[name].append((ki[None], vi[None]))
            keys.append(ki)
            values.append(vi)
        scores = q @ torch.cat(keys, 1).transpose(1, 2) / q.size(-1) ** 0.5
        if leak and depth == len(model.layers) - 1:
            # The last layer has already written K and V. Corrupt only B0.
            i = next(i for i, (r, p, _) in enumerate(plan["rows"]) if (r, p) == ("B", 0))
            mask[i, spec["keys"].index(("A", 0))] = True
        probs = scores.masked_fill(~mask, -torch.inf).softmax(-1)
        out = (probs @ torch.cat(values, 1)).transpose(0, 1).reshape(len(ids), -1)
        x = x + layer.proj(out)
        z = rms_norm(x, layer.norm2)
        x = x + layer.down(F.silu(layer.gate(z)) * layer.up(z))
    return model.head(rms_norm(x, model.norm)), updated


def verify(model, segments, known, logits, updated):
    """Oracle takes the whole prefix. It has no packed layout or old cache."""
    pos, worst = 0, 0.0
    for name in segments["order"]:
        seg = segments["requests"][name]
        begin, count = seg["past"], len(seg["input"])
        prefix = known[name][: begin + count]
        if prefix[begin:] != seg["input"]:
            raise ValueError("input differs from request")
        full, kv = model(torch.tensor([prefix]))
        worst = max(
            worst,
            cache_error(updated[name], kv),
            error(logits[pos : pos + count], full[0, begin:], name),
        )
        pos += count
    return worst


def select(row, draw=None):
    if draw is None:
        return int(row.argmax())
    cdf = row.softmax(-1).cumsum(0)
    cdf[-1] = 1.0
    return int(torch.searchsorted(cdf, draw, right=True))


@torch.no_grad()
def compare(case, planner):
    from checks.contract import checked

    model = build()
    scores, history = model(torch.tensor([[2, 5, 7]]))
    token = select(scores[0, -1], 0.42)
    known = {"A": [2, 5, 7, token], "B": [4, 2]}
    plan = checked(planner, case)
    good, kv = packed(model, plan, {"A": history})
    delta = verify(model, case, known, good, kv)
    result = dict(
        plan=plan,
        layout=layout(plan),
        max_error=delta,
        next_ids={r: select(good[i]) for r, i in plan["next"].items()},
    )
    if plan["score"]:
        name, target, i = plan["score"][0]
        bad, other = packed(model, plan, {"A": history}, leak=True)
        for r in kv:
            if cache_error(kv[r], other[r]) != 0:
                raise AssertionError("unexpected KV change")

        def lp(y):
            return float(y[i].log_softmax(-1)[known[name][target]])

        diffs = (bad - good).abs().amax(-1).tolist()
        if not (diffs[i] > 1e-5 and sum(x > 0 for x in diffs) == 1):
            raise AssertionError("fault should change only B0")
        result.update(score=lp(good), leak_score=lp(bad), logit_errors=diffs, kv_unchanged=True)
    return result
