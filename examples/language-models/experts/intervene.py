"""Intervene at one level of the router at a time. Use only the union of the two sets."""
from pathlib import Path
import sys

import torch
from hybrid import route, relu2, swiglu, n_branches
from mixers import qwen, nemotron, select
from weights import load


def experiment(s, tokens, params):
    q = s == "q"
    mixer = qwen if q else nemotron
    w = select(params, "layers.0.mlp." if q else "layers.1.mixer.")
    inputs = [mixer(ids, params)[1] for ids in tokens]
    r = torch.stack([a[-1] for a in inputs])
    routes = [route(a, w, s) for a in inputs]  # keep all eight input rows per prompt
    idx = torch.stack([row[0][-1] for row in routes])
    scores = torch.stack([row[2][-1] for row in routes])
    both = sorted(set(idx.flatten().tolist()))

    def values(x):
        if q:
            def expert(i):
                a, b = (w[f"experts.gate_up_proj/{i}"] @ x).chunk(2)
                return swiglu(a, b, w[f"experts.down_proj/{i}"])
        else:
            v = w["fc1_latent_proj.weight"] @ x

            def expert(i):
                y = relu2(v, select(w, f"experts.{i}."))
                return w["fc2_latent_proj.weight"] @ y
        return torch.stack([expert(i) for i in both])

    ev = [values(x) for x in r]
    mask = [(torch.tensor(both)[:, None] == ids).any(1) for ids in idx]

    def terms(x, raw, chosen):
        weights = scores[raw, both] * mask[chosen]
        weights = weights / weights.sum() * (1 if q else 5)
        return weights[:, None] * ev[x]

    for steps in [[(0,0,0), (1,0,0), (1,1,0), (1,1,1)],
                  [(0,0,0), (0,0,1), (0,1,1), (1,1,1)]]:
        points = [terms(*i) for i in steps]
        total = (points[3]-points[0]).sum(0)
        diffs = []
        print("model", s, "total", round(total.norm().item(), 7))
        for i in range(3):
            diff = points[i+1]-points[i]
            diffs.append(diff.sum(0))
            j = diff.norm(dim=-1).argmax().item()
            print(steps[i], "->", steps[i+1], f"L2={diffs[-1].norm():.8f}",
                  f"max_single={both[j]} norm={diff[j].norm():.8f}")
        torch.testing.assert_close(sum(diffs), total)
    for j, expert in enumerate(both):
        if mask[0][j] != mask[1][j]:
            print("changed", expert, "expert output norms",
                  *(round(float(e[j].norm()), 6) for e in ev))


    if not q:
        bias_boundary(inputs[0], w)


def bias_boundary(x, w):
    # Freeze all states and uncorrected scores. Perturb one selection bias.
    key = "gate.e_score_correction_bias"
    ids, coeff, scores, rank, margin = route(x, w, "n")
    winners = ids[-1].tolist()
    print("France boundary", rank[-1].topk(23).indices[-2:].tolist(), f"{margin[-1]:.10f}")
    base = n_branches(x[-1], w, winners, coeff[-1])[0]
    for shift in (0.00006, 0.00007):
        bias = w[key].clone()
        bias[97] += shift
        alt, weights, raw, _, _ = route(x, {**w, key: bias}, "n")
        assert torch.equal(scores, raw)
        chosen = alt[-1].tolist()
        out = n_branches(x[-1], w, chosen, weights[-1])[0]
        print(f"bias97+{shift:.5f}", "removed", sorted(set(winners) - set(chosen)),
              "added", sorted(set(chosen) - set(winners)), f"delta={(out-base).norm():.8f}")


if __name__ == "__main__":
    torch.set_num_threads(2)
    model, cache = sys.argv[1:]
    experiment(model, *load(Path(cache), model))
