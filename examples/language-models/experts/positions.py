"""Separate input paths into the recurrent state and inspect the first router."""
import argparse
import json
from pathlib import Path

import torch
from hybrid import route, n_branches
from mixers import qwen, nemotron, select
from weights import load


def common(a, b):
    return len(set(a.tolist()) & set(b.tolist()))


def distance(a, b):
    return round((a-b).norm().item(), 8)


def compare(model, tokens, params):
    mixer, prefix = (qwen, "layers.0.mlp.") if model == "q" else (nemotron, "layers.1.mixer.")
    w = select(params, prefix)
    rows = []
    for seq in tokens:
        states = []
        _, x, conv = mixer(seq, params, trace=states)
        ids, coeff, scores, _, _ = route(x, w, model)
        # Compare vectors in expert ID order. An absent expert has coefficient 0.
        weights = torch.zeros_like(scores).scatter_(-1, ids, coeff)
        rows.append((conv, torch.stack(states), x, weights, ids))

    assert [i for i, (l, r) in enumerate(zip(*tokens, strict=True)) if l != r] == [3]
    f, j = rows
    for left, right in zip(f, j, strict=True):
        assert torch.equal(left[:3], right[:3])
    assert torch.equal(f[0][-1], j[0][-1])
    assert not torch.equal(f[2][-1], j[2][-1])
    # Keep the Japan text, convolution and all tensor shapes. Swap just S_6.
    _, patched, local = mixer(tokens[1], params, before_last=f[1][6])
    ids, coeff, scores, _, _ = route(patched, w, model)
    assert torch.equal(local, j[0]) and torch.equal(patched[:7], j[2][:7])
    assert torch.equal(patched[7], f[2][7]) and torch.equal(ids[7], f[4][7])
    assert torch.equal(torch.zeros_like(scores).scatter_(-1, ids, coeff)[7], f[3][7])
    # Cross the post-convolution vectors and the remaining projections.
    # In this first mixer only the gates (Qwen) or step (Nemotron) can
    # otherwise carry the change at row 3 to the recurrent state at row 6.
    combos = {}
    for text, source, label in ((0,0,"FF"), (0,1,"FJ"), (1,0,"JF"), (1,1,"JJ")):
        _, r, _ = mixer(tokens[text], params, local_override=rows[source][0])
        choice, coeff, _, priority, _ = route(r, w, model)
        if text == source:
            assert torch.equal(r, rows[text][2])
        winners = choice[7].tolist()
        baseline = set(f[4][7].tolist())
        item = dict(router_to_F=distance(r[7], f[2][7]),
                    added=sorted(set(winners)-baseline), removed=sorted(baseline-set(winners)))
        if model == "n":
            y, _ = n_branches(r[7], w, winners, coeff[7], report=False)
            if label == "FF":
                y0 = y
            item["routed_to_F"] = distance(y, y0)
            item["priority97_minus171"] = round((priority[7,97] - priority[7,171]).item(), 9)
        combos[label] = item
    return {
        "paths_text_conv": combos,
        "k": f[4].shape[-1],
        "conv": [distance(a,b) for a,b in zip(f[0], j[0])],
        "state": [distance(a,b) for a,b in zip(f[1], j[1])],
        "router": [distance(a,b) for a,b in zip(f[2], j[2])],
        "weights": [distance(a,b) for a,b in zip(f[3], j[3])],
        "common": [common(a,b) for a,b in zip(f[4], j[4])],
        "of_within_F_J": [common(z[4][2], z[4][7]) for z in rows],
        "patched_router_to_F": distance(patched[7], f[2][7]),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model", choices=["q", "n"])
    parser.add_argument("cache", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    print(json.dumps(compare(args.model, *load(args.cache, args.model)), indent=2))
