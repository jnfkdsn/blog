"""Local sources, per-rank expert weights, and a separate unsharded oracle."""
import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F


def small():
    # Labels identify request instances, the other coordinates are attempt and position.
    keys = [[0, 1, 32], [1, 2, 7], [2, 1, 0], [3, 1, 7]]
    x = torch.arange(32, dtype=torch.float32).view(4, 8) / 8 - 2
    choices = torch.tensor([[0, 4], [4, 5], [1, 4], [2, 5]])
    a = torch.tensor([[.25, .75], [.25, .75], [.5, .5], [.75, .25]])
    g = torch.Generator().manual_seed(92)
    bank = {i: (torch.randint(-7, 8, (8, 8), generator=g, dtype=torch.int8),
                torch.tensor([(i + 1) / 64])) for i in range(6)}
    return keys, x, choices, a, bank, [0, 0, 1, 1], torch.zeros_like(x)


def qwen(folder, cache, output):
    # Optional bridge to the versioned language-models lab. No network calls.
    sys.path.insert(0, str(folder.resolve()))
    from hybrid import qwen as prefix, route, select, q_branches
    from weights import load

    manifest = json.loads((folder / "q.json").read_text())
    assert manifest["revision"] == "345d467b117d1fd5eda9b879a5988de9ae5f47a7"
    tokens, params = load(cache, "q")
    w = select(params, "layers.0.mlp.")
    gates, hidden, pairs, coeff, side, baseline = [], [], [], [], [], []
    for ids in tokens:
        h, rows, _ = prefix(ids, params)
        idx, weight, *_ = route(rows, w, "q")
        gates.append(idx.tolist())
        hidden.append(rows[-1])
        chosen = idx[-1].tolist()
        y, shared = q_branches(rows[-1], w, chosen, weight[-1])
        side.append(h[-1] + shared)
        baseline.append(y)
        pairs.append(chosen)
        coeff.append(weight[-1])
    (output / "routes.json").write_text(json.dumps(dict(revision=manifest["revision"],
        tokens=tokens, picks=gates, hidden=rows.shape[-1], experts=len(w["gate.weight"])), indent=2) + "\n")
    bank = {i: (w[f"experts.gate_up_proj/{i}"], w[f"experts.down_proj/{i}"])
            for i in sorted(set(sum(pairs, [])))}
    data = ([[i, 1, len(ids)-1] for i, ids in enumerate(tokens)],
            torch.stack(hidden), torch.tensor(pairs), torch.stack(coeff), bank, [0, 1], torch.stack(side))
    return data, torch.stack(baseline)


def apply(pair, x):
    u, v = pair
    if u.dtype == torch.int8:
        return F.linear(x, u.float() * v)
    gate, up = F.linear(x, u).chunk(2, -1)
    return F.linear(F.silu(gate) * up, v)


def oracle(x, picks, coeff, bank):
    rows = []
    for z, ids, weights in zip(x, picks, coeff):
        rows.append(sum(w * apply(bank[int(i)], z) for i, w in zip(ids, weights)))
    return torch.stack(rows)


def next_gate(x):
    g = torch.Generator().manual_seed(17)
    return F.linear(x, torch.randn(6, 8, generator=g)).topk(2).indices


def prepare(out, source=None):
    if source:
        data, reference = qwen(*source, out)
    else:
        data = small()
    keys, x, picks, alpha, bank, origin, side = data
    layout = [[], [], []]
    for e in sorted(bank):
        layout[e % 3 if source else e // 2].append(e)
    for r, local in enumerate(layout):
        take = [i for i, src in enumerate(origin) if src == r]
        torch.save(dict(keys=[keys[i] for i in take], x=x[take], picks=picks[take],
                        alpha=alpha[take], side=side[take], layout=layout, bank=[bank[e] for e in local]),
                   out / f"input{r}.pt")
    if source:
        assert torch.allclose(reference, oracle(x, picks, alpha, bank), atol=1e-5, rtol=1e-5)
    else:
        reference = oracle(x, picks, alpha, bank)
    torch.save(dict(keys=keys, x=x, picks=picks, alpha=alpha, bank=bank, origin=origin,
                    side=side, reference=reference), out / "oracle.pt")
