"""Exhaustive four-step distributions. No sampling, GPU or new forward passes."""

import json
from math import fsum, isclose, prod
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from decoding.sampling import select
from quality.tasks import RESULTS, TEMP, TREE


def tv(left, right):
    return 0.5 * fsum(abs(left.get(s, 0) - right.get(s, 0)) for s in left.keys() | right.keys())


def kernels(scores, p):
    # Evaluate Q even at prefixes removed by one of its ancestors.
    return {h: select(z, range(10), TEMP, 10, p) for h, z in scores.items()}


def levels(rows):
    yield (current := {"": 1.0})
    for _ in range(4):
        current = {
            h + str(i): prob * rows[h].get(i, 0.0)
            for h, prob in current.items()
            for i in range(10)
        }
        assert isclose(fsum(current.values()), 1.0, abs_tol=1e-14, rel_tol=0)
        yield current


def compare(baseline, scores, p, answer):
    other = kernels(scores, p)
    left, right = list(levels(baseline)), list(levels(other))
    weighted, first = [], []
    local = {h: tv(row, other[h]) for h, row in baseline.items()}
    for t in range(4):
        weighted.append(fsum(w * local[h] for h, w in left[t].items()))
        # Count each lost leaf exactly once, on its first deleted edge.
        first.append(
            fsum(
                w
                for s, w in left[t + 1].items()
                if right[t][s[:-1]] > 0 and right[t + 1][s] == 0
            )
        )
    a, b = left[-1], right[-1]
    distance = tv(a, b)
    assert max(local.values()) <= 1 - p + 1e-14
    assert all(b[s] == 0 or b[s] + 1e-15 >= w for s, w in a.items())
    assert abs(distance - fsum(first)) < 1e-14 and distance <= fsum(weighted) + 1e-14
    n = sum(w > 0 for w in b.values())
    print(
        f"p={p:.2f} support={n} TV={distance:.9f} max_row={max(local.values()):.9f} "
        f"P({answer})={b[answer]:.9f} hit8={1 - (1 - b[answer]) ** 8:.9f}"
    )
    for name, terms in (("P-weighted", weighted), ("first cut", first)):
        print(name, *(f"{v:.9f}" for v in terms), f"sum={fsum(terms):.9f}")
    return n, b[answer]


def perturb(scores):
    # Construct a boundary, then hold it fixed across two sets of scores.
    changed = list(scores["2"])
    changed[6] += 1e-4
    second = {**scores, "2": changed}
    x, y = (kernels(s, 1)["2"] for s in (scores, second))
    threshold = (x[6] + y[6]) / 2
    print("constructed p", threshold)
    for p in (1, 0.95, threshold):
        a, b = kernels(scores, p), kernels(second, p)
        la, lb = list(levels(a)), list(levels(b))
        mass = la[1]["2"]
        delta = tv(a["2"], b["2"])
        total = tv(la[-1], lb[-1])
        assert abs(mass * delta - total) < 1e-14
        print(
            f"p={p:.9f} P(2)={mass:.9f} local={delta:.9f} sequence={total:.9f} "
            f"support at 2: {list(a['2'])} -> {list(b['2'])}"
        )


def spellings():
    """Collapse the four allowed paths into the two displayed strings (chapter 36)."""
    records = json.loads((RESULTS.parent / "decoding/model.json").read_text())["words"]["rows"]

    def distribution(p):
        tables = {}
        for row in records:
            ids = row["allowed"]
            # The saved log probabilities differ from the logits by a row constant.
            kept = select(row["logp"], range(len(ids)), 1, len(ids), p)
            tables[tuple(row["prefix"])] = {ids[i]: mass for i, mass in kept.items()}

        def probability(path):
            return prod(tables[path[:i]].get(x, 0) for i, x in enumerate(path))

        leaves = {(13048,): "Hi", (47978,): "Ho", (39, 72): "Hi", (39, 78): "Ho"}
        paths = {s: probability(s + (151645,)) for s in leaves}
        texts = {t: fsum(paths[s] for s in paths if leaves[s] == t) for t in ("Hi", "Ho")}
        assert abs(fsum(paths.values()) - 1) < 1e-14
        print("p", p, "paths", paths, "Hi", texts["Hi"])
        return paths, texts

    a, u = distribution(1)
    b, v = distribution(0.999)
    assert all(v.values()) and 0 < tv(u, v) < tv(a, b)
    print("path TV", tv(a, b), "text TV", tv(u, v))


def main():
    tree = json.loads((RESULTS / "tree.json").read_text())
    scores = tree["scores"]
    assert tree["factors"] == list(TREE) and len(scores) == 1111
    answer = str(prod(TREE))
    ref = kernels(scores, 1)
    print("factors", TREE, "T", TEMP, "after 2", ref["2"])
    for p in (1, 0.99, 0.95, 0.90):
        compare(ref, scores, p, answer)
    perturb(scores)
    spellings()


if __name__ == "__main__":
    main()
