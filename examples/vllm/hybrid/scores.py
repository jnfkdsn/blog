"""Reduce the two complete, pre-constraint vocabulary vectors per continuation."""

import json
from pathlib import Path
import sys
import numpy as np


def pair(root, mode, uid):
    meta = json.loads((root / mode / "events.json").read_text())["requests"][uid]
    # Internal, unreported prefill chunks may compute logits as well.
    samples = [x for x in meta["steps"] if x["answers"]]
    assert [s["answers"][0][1] for s in samples] == [[6602], [6602, 6602]]
    arrays = []
    for step in samples:
        file = root / mode / (step["raw"] + ".f32")
        z = np.fromfile(file, dtype=np.float32).astype(np.float64)
        assert z.shape == (248320,) and np.isfinite(z).all() and z.argmax() == step["top"]
        arrays.append(z)
    return np.stack(arrays)


def prob(x):
    y = np.exp(x - x.max())
    return y / y.sum()


def stats(x, y):
    return dict(
        different=int((x != y).sum()),
        max_abs=float(abs(x - y).max()),
        tv=float(abs(prob(x) - prob(y)).sum() / 2),
    )


def compare(root):
    z = {
        uid: pair(root, "on", uid)
        for uid in ("cold", "hit", "repeat", "C", "restored", "conv", "state")
    }
    z["off"] = pair(root, "off", "C")
    z["lineage"] = pair(root, "lineage", "C")
    summaries = {}
    for key, p in z.items():
        rows = []
        for i, x in enumerate(p):
            rows.append(
                dict(
                    first=int(x.argmax()),
                    joint_max=np.flatnonzero(x == x.max()).tolist(),
                    selected={str(k): float(x[k]) for k in [13, 220, 317, 383, 806]},
                    versus_hit=stats(x, z["hit"][i]),
                    versus_cold=stats(x, z["cold"][i]),
                )
            )
        summaries[key] = rows
    return summaries


if __name__ == "__main__":
    root = Path(sys.argv[1])
    data = compare(root)
    for k, rows in data.items():
        print(
            k,
            [
                (
                    s["joint_max"],
                    s["versus_hit"]["different"],
                    round(s["versus_hit"]["tv"], 7),
                )
                for s in rows
            ],
        )
    (root / "scores.json").write_text(json.dumps(data, indent=2) + "\n")
