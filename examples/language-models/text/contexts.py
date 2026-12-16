"""Change segmentation, context width and weighting on the same eight messages.

With no flag, only the standard library is needed. With --fit, also compare
the frequency optimum to trained CPU networks. EOS counts as a target.
"""
from collections import Counter, defaultdict
from fractions import Fraction as F
from math import log
import argparse

from pairs import encode
from reports import BOS, EOS, OUTPUT, REPORTS


def rows(split, width, per_message):
    for text in REPORTS:
        tokens = split(text) + [EOS]
        weight = F(1, len(tokens)) if per_message else F(1)
        history = [BOS] * width
        for target in tokens:
            yield tuple(history[-width:]), target, weight
            history.append(target)


def optimum(data):
    table = defaultdict(Counter)
    for history, target, weight in data:
        table[history][target] += weight
    dist = {}
    total = 0.0
    for history, row in table.items():
        mass = sum(row.values())
        dist[history] = {k: v / mass for k, v in row.items()}
        total -= sum(float(v) * log(dist[history][k]) for k, v in row.items())
    return dist, total, total / sum(w for _, _, w in data)


def fit(data, split, key, lower_bound, expected):
    import torch
    from torch import nn
    from torch.nn import functional as loss_fn

    torch.set_num_threads(1)
    torch.manual_seed(17)
    # Use a dense list of output classes. BPE keeps IDs 8 and 9 for inputs,
    # while BOS, input ID 7, must never be a target.
    inputs = list(OUTPUT + BOS)
    outputs = list(OUTPUT)
    if split is encode:
        inputs.extend(["雨天", "下雨"])
        outputs.extend(["雨天", "下雨"])
    ix = lambda h: [inputs.index(c) for c in h]
    x = torch.tensor([ix(h) for h, _, _ in data])
    y = torch.tensor([outputs.index(c) for _, c, _ in data])
    weights = torch.tensor([float(w) for _, _, w in data], dtype=torch.float64)
    model = nn.Sequential(
        nn.Embedding(len(inputs), 4), nn.Flatten(1),
        nn.Linear(4 * x.size(1), 12), nn.Tanh(), nn.Linear(12, len(outputs))
    ).double()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.03)

    def objective():
        losses = loss_fn.cross_entropy(model(x), y, reduction="none")
        return (losses @ weights) / weights.sum()

    for _ in range(500):
        optimizer.zero_grad()
        objective().backward()
        optimizer.step()
    with torch.no_grad():
        loss = objective().item()
        p = model(torch.tensor([ix(key)])).softmax(-1)[0, outputs.index("了")].item()
    print(f"  fitted p(了)={p:.7f} mean={loss:.7f}")
    assert abs(p - float(expected)) < .005
    assert lower_bound - 1e-12 <= loss < lower_bound + .002


def main(train):
    assert encode("下雨") == ["下雨"] and encode("下雨了") == ["下雨", "了"]
    assert encode("大雨") == ["大", "雨"] and encode("大雨天") == ["大", "雨天"]
    total_losses = []
    for split, width in [(list, 1), (list, 2), (encode, 1)]:
        data = list(rows(split, width, False))
        dist, total, average = optimum(data)
        total_losses.append(total)
        print(f"{split.__name__} width={width} targets={len(data)} "
              f"min sum={total:.8f} mean={average:.8f}")
        if split is encode:
            assert len(data) == 25 and ("雨",) not in dist
        else:
            assert len(data) == 31
    assert abs(total_losses[1] - total_losses[2]) < 1e-12
    print("Meanings of fixed inputs differ even when the optimal totals coincide.")
    for split, width, label, expected in [
        (list, 2, "character", [F(3,4), F(9,13)]),
        (encode, 1, "BPE", [F(3,4), F(2,3)]),
    ]:
        key = tuple(split("下雨"))
        for per_message, target in zip([False, True], expected):
            data = list(rows(split, width, per_message))
            dist, _, bound = optimum(data)
            assert dist[key] == {"了": target, EOS: 1 - target}
            assert sum(w for _, _, w in data) == (len(REPORTS) if per_message else len(data))
            print(label, "message" if per_message else "token", key,
                  "optimum p(了)", target, "p(止)", 1 - target)
            if train:
                fit(data, split, key, bound, target)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fit", action="store_true", help="also train four small networks")
    main(parser.parse_args().fit)
