"""Compare sparse assignment policies on the same six rows, two choices each."""
from math import comb, ceil

NAMES = "ABCDEF"
SCORES = [[6,4,2,1], [7,1,3,2], [11,9,2,1],
          [8,.5,1,2], [6,.5,2,1], [2,6,1,4]]
VALUE = [2, -1, 4, .5]  # one output coordinate for each expert
K = 2


def budget():
    d = 2048
    for n, k, m, shared in [(4, 2, 1024, 0), (8, 4, 512, 0), (7, 3, 512, 512)]:
        p, common = 3*d*m, 3*d*shared
        router = n*d
        print(n, k, "subsets", comb(n, k), "stored", n*p + common,
              "active", k*p + common, "router", router)


def dispatch(rows, policy, factor=1., scores=SCORES):
    limit = ceil(factor * len(rows)*K/len(VALUE))
    rank = {i: sorted(range(4), key=scores[i].__getitem__, reverse=True) for i in rows}
    bins = [[] for _ in VALUE]
    overflow = []
    for i in rows:
        for e in rank[i][:K]:
            if len(bins[e]) < limit or policy == "all":
                bins[e].append(i)
            else:
                overflow.append((i,e))
    # Reserve all original places before considering fallback choices.
    if policy == "redirect":
        for i, _ in overflow:
            for e in rank[i][K:]:
                if len(bins[e]) < limit and i not in bins[e]:
                    bins[e].append(i)
                    break
            else:
                raise ValueError("No spare expert for that row")
    return rank, bins, overflow


def compute(rows, policy, factor=1., scores=SCORES):
    rank, bins, overflow = dispatch(rows, policy, factor, scores)
    # Scatter weighted expert results back to their original rows.
    output = {i: 0 for i in rows}
    for e, batch in enumerate(bins):
        for i in batch:
            denom = (rank[i][:K] if policy == "drop"
                     else [j for j,b in enumerate(bins) if i in b])
            output[i] += VALUE[e] * scores[i][e] / sum(scores[i][j] for j in denom)
    print(policy, " ".join("".join(NAMES[i] for i in b) for b in bins),
          "overflow", overflow, "y", [round(output[i], 6) for i in sorted(rows)])
    return output


if __name__ == "__main__":
    budget()
    rows = list(range(6))
    y = compute(rows, "all")
    base = {p: compute(rows, p) for p in ("drop", "renorm", "redirect")}
    assert y == compute(rows[::-1], "all")
    assert base["drop"] != compute(rows[::-1], "drop")
    assert y == compute(rows, "drop", 1.5)

    # F is later than D. The same C=3 reserves first choices for the whole sequence.
    alternate = [*SCORES[:-1], SCORES[1]]
    print("only F changes, scores", alternate[-1])
    for policy in ("drop", "redirect"):
        other = compute(rows, policy, scores=alternate)
        print("D", policy, round(base[policy][3], 6), "->", round(other[3], 6))
        assert other[3] == (.1 if policy == "drop" else .2)
