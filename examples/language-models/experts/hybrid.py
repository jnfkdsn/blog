"""One genuine prefix, through the first expert block, without later layers."""
import argparse
from pathlib import Path

import torch
import torch.nn.functional as F

from mixers import qwen, nemotron, select
from weights import load

PROMPTS = ["The capital of France is the city of", "The capital of Japan is the city of"]


def route(r, w, model):
    logits = F.linear(r, w["gate.weight"])
    if model == "q":
        score = logits.softmax(-1)
        priority, k, scale = score, 8, 1
    else:
        score = logits.sigmoid()
        priority = score + w["gate.e_score_correction_bias"]
        k, scale = 22, 5  # n_group = topk_group = 1
    order = priority.topk(k + 1)
    ids = order.indices[..., :k]
    raw = score.gather(-1, ids)
    coeff = scale * (raw / (raw.sum(-1, keepdim=True) + 1e-20))
    margin = order.values[..., k - 1] - order.values[..., k]
    return ids, coeff, score, priority, margin


def swiglu(gate, up, down):
    return F.linear(F.silu(gate) * up, down)


def q_branches(r, w, ids, coeff):
    def expert(i):
        a, b = F.linear(r, w[f"experts.gate_up_proj/{i}"]).chunk(2)
        return swiglu(a, b, w[f"experts.down_proj/{i}"])

    routed = coeff @ torch.stack([expert(i) for i in ids])
    s = select(w, "shared_expert.")
    gate = torch.sigmoid(w["shared_expert_gate.weight"] @ r)
    shared = swiglu(s["gate_proj.weight"] @ r, s["up_proj.weight"] @ r,
                    s["down_proj.weight"])
    print(f"  shared_gate={gate.item():.7f} before_gate={shared.norm():.7f}")
    return routed, shared * gate


def relu2(x, w):
    return w["down_proj.weight"] @ (w["up_proj.weight"] @ x).relu().square()


def n_branches(r, w, ids, coeff, *, report=True):
    v = w["fc1_latent_proj.weight"] @ r
    expand = w["fc2_latent_proj.weight"]
    rows = torch.stack([relu2(v, select(w, f"experts.{i}.")) for i in ids])
    routed = expand @ (coeff @ rows)
    # Can a common linear expansion move across the sum?
    early = coeff @ (rows @ expand.T)
    diff = (early - routed).norm() / routed.norm()
    assert diff < 1e-5
    if report:
        print(f"  latent_norm={v.norm():.7f} expand_early_relative={diff:.3g}")
    return routed, relu2(r, select(w, "shared_experts."))


def evaluate(model, tokens, params):
    if model == "q":
        mixer, prefix, branches = qwen, "layers.0.mlp.", q_branches
    else:
        mixer, prefix, branches = nemotron, "layers.1.mixer.", n_branches
    w = select(params, prefix)
    records, calls = [], []
    for text, ids in zip(PROMPTS, tokens, strict=True):
        h, r, local = mixer(ids, params)
        chosen, coeff, scores, priority, margin = route(r, w, model)
        calls.append(chosen)
        candidates = chosen[-1].tolist()
        print(text, ids)
        print(f"  last: margin={margin[-1]:.8f} sum={coeff[-1].sum():.6f}",
              "earlier rows", chosen[:-1].tolist())
        print("  expert  raw_score  priority  weight")
        for i, alpha in zip(candidates, coeff[-1]):
            print(f"  {i:3d} {scores[-1,i]:10.7f} {priority[-1,i]:10.7f} {alpha:10.7f}")
        raw_ids = scores[-1].topk(len(candidates)).indices
        print("  same as raw top-k", len(set(candidates).intersection(raw_ids.tolist())))
        assert torch.isfinite(r).all() and margin[-1] > 0
        # Only the router input changes. Its weight was stored as BF16.
        assert torch.equal(w["gate.weight"], w["gate.weight"].bfloat16().float())
        alt, _, _, _, gap = route(r.bfloat16().float(), w, model)
        changed = set(alt[-1].tolist())
        print(f"  round_input_only: margin={gap[-1]:.8f}",
              "removed", sorted(set(candidates) - changed), "added", sorted(changed - set(candidates)))
        routed, shared = branches(r[-1], w, candidates, coeff[-1])
        output = h[-1] + (routed + shared)
        assert torch.isfinite(output).all()
        records.append(dict(conv=local[-1], h=h[-1], r=r[-1],
                            weights=torch.zeros_like(scores[-1]).scatter_(0, chosen[-1], coeff[-1]),
                            routed=routed, shared=shared, y=output))
        print("  L2", " ".join(f"{k}={v.norm():.7f}" for k, v in records[-1].items()))
    a, b = records
    assert tokens[0][-4:] == tokens[1][-4:] and torch.equal(a["conv"], b["conv"])
    counts = torch.cat(calls).flatten().bincount()
    print("calls if processing all rows", int(counts.sum()), "distinct", int((counts > 0).sum()),
          "peak", int(counts.max()), "experts at peak", (counts == counts.max()).nonzero().flatten().tolist())
    print("shared last ids", len(set(calls[0][-1].tolist()).intersection(calls[1][-1].tolist())))
    print("L2 delta", " ".join(f"{k}={(a[k]-b[k]).norm():.7f}" for k in a))
    return records


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model", choices=["q", "n"])
    parser.add_argument("cache", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    evaluate(args.model, *load(args.cache, args.model))
