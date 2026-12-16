"""Fit one- and two-character neural language models to identical targets on CPU."""
import argparse
import json
from pathlib import Path
from collections import Counter, defaultdict
from math import log
import torch
from torch import nn
from torch.nn import functional as F
from reports import INPUT, OUTPUT, BOS, ID, REPORTS, observations


def window(prefix, width):
    return (BOS * width + prefix)[-width:]


def context(prefix, width):
    return [ID[c] for c in window(prefix, width)]


def examples(width):
    counts = defaultdict(Counter)
    xs, ys = [], []
    for text in REPORTS:
        for h, t in observations(text):
            counts[window(h, width)][t] += 1
            xs.append(context(h, width))
            ys.append(ID[t])
    # The infimum of mean cross-entropy for a free distribution per context.
    best = sum(n * log(sum(row.values()) / n)
               for row in counts.values() for n in row.values()) / len(xs)
    return torch.tensor(xs), torch.tensor(ys), best


def fit(width, steps=500, *, hide_first=False):
    torch.manual_seed(17)
    model = nn.Sequential(
        nn.Embedding(len(INPUT), 4), nn.Flatten(1),
        nn.Linear(width * 4, 12), nn.Tanh(), nn.Linear(12, len(OUTPUT))
    ).double()
    x, y, best = examples(width)
    if hide_first:
        assert width == 2
        x[:, 0] = ID[BOS]
        best = examples(1)[2]
    assert len(y) == 31
    single = width == 1 or hide_first
    opt = torch.optim.Adam(model.parameters(), lr=0.03)
    for _ in range(steps):
        opt.zero_grad()
        loss = F.cross_entropy(model(x), y)
        loss.backward()
        opt.step()
    with torch.no_grad():
        loss = F.cross_entropy(model(x), y).item()
        assert best - 1e-12 <= loss < best + 0.001
        print(f"width={width} hide_first={hide_first} params={sum(t.numel() for t in model.parameters())} targets={len(y)} lower bound={best:.8f} trained={loss:.8f}")
        samples = ["下雨", "大雨"]
        rows = torch.tensor([context(s, width) for s in samples])
        if hide_first:
            rows[:, 0] = ID[BOS]
        logits = model(rows)
        dist = logits.softmax(-1)
        if not single:
            vectors = model[0](rows)
            hidden = model[:4](rows)
            u, bias = model[-1].weight, model[-1].bias
            torch.testing.assert_close(hidden @ u.T + bias, logits)
            torch.testing.assert_close(torch.log(dist[0, 3]/dist[0, 6]),
                                       logits[0, 3]-logits[0, 6])
            for name, value in [('input', vectors[0]), ('hidden', hidden[0]),
                                ('output weights for 了',u[3]), ('bias for 了',bias[3]),
                                ('scores',logits[0])]:
                print(name, [round(float(v), 6) for v in value.flatten()])
        for h, row in zip(samples, dist):
            print(h, " ".join(f"{c}={row[ID[c]]:.6f}" for c in OUTPUT))
        assert torch.equal(dist[0], dist[1]) == single
        idx = [ID[c] for c in "了天止"]
        reference = [[.5, 1/3, 1/6]] * 2 if single else [[.75, 0, .25], [0, 1, 0]]
        torch.testing.assert_close(dist[:, idx], dist.new_tensor(reference), atol=.005, rtol=0)
        # Keep earlier characters out of sight while fixing the last two.
        assert context("天下雨", width) == context("雪下雨", width)
        return model


def export(model, path):
    """Save the 231 learned scalars for the interactive forward pass."""
    middle, head = model[2], model[4]
    params = dict(tokens=INPUT, outputs=OUTPUT, E=model[0].weight.tolist(),
                  W=middle.weight.tolist(), b=middle.bias.tolist(),
                  U=head.weight.tolist(), c=head.bias.tolist())
    path.write_text(json.dumps(params, ensure_ascii=False, indent=2) + "\n",
                    encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export", type=Path, help="save the two-character parameters as JSON")
    args = parser.parse_args()
    torch.set_num_threads(1)
    fit(1)
    model = fit(2)
    if args.export:
        export(model, args.export)
    fit(2, hide_first=True)
