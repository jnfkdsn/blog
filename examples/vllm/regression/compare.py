"""Reduce local BF16 dumps, matching a logit row by logical request and position."""

import argparse
import json
from pathlib import Path
import numpy as np
from engine import MODES, BASE


def gather(folder):
    def read(n, name):
        words = np.fromfile(folder / f"{n}-{name}.bf16", dtype="<u2")
        arr = (words.astype(np.uint32) << 16).view(np.float32)
        assert np.isfinite(arr).all()
        return arr

    scores = {}
    pages = {}
    for e in json.loads((folder / "run.json").read_text())["events"]:
        if e["event"] != "device":
            continue
        n = e["number"]
        zs = read(n, "scores").reshape(len(e["names"]), 151936)
        for i, z in enumerate(zs):
            p = e["pos"][e["take"][i]]
            key = e["names"][i] + "@" + str(p)
            assert (
                key not in scores
                and p == e["lengths"][i] - 1
                and int(z.argmax()) == e["top"][i]
            )
            scores[key] = z.astype(np.float64)
            if i == 0 and (folder / f"{n}-page.bf16").exists():
                kv = read(n, "page")
                assert kv.size == 28 * 8 * 16 * 256
                pages[key] = kv
    return scores, pages


def distribution(z):
    w = np.exp(z - z.max())
    return w / w.sum()


def diff(x, y):
    return dict(
        words=int((x.view(np.uint32) != y.view(np.uint32)).sum()),
        linf=float(abs(x - y).max()),
    )


def check(x, y):
    p, q = map(distribution, (x, y))
    return dict(
        top=[int(x.argmax()), int(y.argmax())],
        gap=float(x.max() - np.partition(x, -2)[-2]),
        tv=float(abs(p - q).sum() / 2),
        changed=int((x != y).sum()),
        linf=float(abs(x - y).max()),
    )


def compare(root):
    raw = {m: gather(root / f"observe-{m}-fixed") for m in MODES}
    result = {}
    for l, r in [("se", m) for m in MODES[1:]] + [("ag", "guard")]:
        a, b = raw[l]
        c, d = raw[r]
        assert a.keys() == c.keys() and b.keys() == d.keys()
        result[l + "-" + r] = dict(
            scores={k: check(a[k], c[k]) for k in a},
            pages={k: diff(b[k], d[k]) for k in b},
        )
    for m, (a, b) in raw.items():
        result[m] = dict(
            suffix=check(a["A@16"], a["suffix@16"]),
            prefix=diff(b["A@15"], b["suffix@16"]),
            new_data=diff(b["old@32"], b["reuse@32"]),
            rewrite=diff(b["reuse@32"], b["control@32"]),
            continuation=[check(a[f"reuse@{i}"], a[f"control@{i}"]) for i in (32, 33)],
        )
    return result


def burst(left, right):
    """Compare every selected position of the matched partial-admission probes."""
    paths = [Path(left), Path(right)]
    a, b = [json.loads((p / "run.json").read_text()) for p in paths]
    assert a["batches"] == b["batches"] and a["probe"].keys() == b["probe"].keys()
    results = {}
    for key, u in a["probe"].items():
        v = b["probe"][key]
        assert u["names"] == v["names"] and u["pos"] == v["pos"]
        n = len(u["names"])
        scores = []
        for p in paths:
            words = np.fromfile(p / f"probe-{key}.bf16", dtype="<u2")
            z = (
                (words.astype(np.uint32) << 16)
                .view(np.float32)
                .reshape(n, 151936)
                .astype(np.float64)
            )
            assert np.isfinite(z).all()
            scores.append(z)
        results[key] = [check(y, z) for y, z in zip(*scores)]
    return dict(same_answers=a["answers"] == b["answers"], scores=results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=BASE / "runs/regression")
    parser.add_argument(
        "--burst",
        nargs=2,
        metavar=("BASE", "MODIFIED"),
        type=Path,
        help="Two partial-admission pressure directories",
    )
    a = parser.parse_args()
    print(json.dumps(burst(*a.burst) if a.burst else compare(a.root), indent=2))
