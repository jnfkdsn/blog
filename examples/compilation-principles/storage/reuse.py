"""Snapshot semantics, live capacity and contiguous address placement."""

from itertools import permutations


def adjacent(values, reverse=False):
    x = list(values)
    if not x:
        raise ValueError("need at least one item")
    for i in sorted(range(len(x) - 1), reverse=reverse):
        x[i] = x[i] + x[i + 1]
    return x[:-1]


def rows(x, b, *, share_bias=False):
    """Run in order. Reuse the bias as row zero only to exhibit the defect."""
    if not b or any(len(row) != len(b) for row in x):
        raise ValueError("expected nonempty rows with one bias per column")
    bias = list(b)
    out = []
    for i, row in enumerate(x):
        y = bias if share_bias and i == 0 else [0] * len(b)
        for j in range(len(b)):
            y[j] = row[j] + bias[j]
        high = max(y)
        for j in range(len(b)):
            y[j] -= high
        out.append(y)
    return out


def peaks(jobs):
    """Each (output, workspace) pair allocates both when the job starts."""
    retained = 0
    for output, work in jobs:
        retained += output
        yield retained + work


def first_fit(requests):
    """(name, size) allocates. (name, None) retires. No moves or alignment gaps."""
    active = {}
    end = 0
    for name, size in requests:
        if size is None:
            del active[name]
        else:
            if size <= 0 or name in active:
                raise ValueError("bad request")
            begin = 0
            for lo, hi in sorted(active.values()):
                if lo - begin >= size:
                    break
                begin = hi
            active[name] = (begin, begin + size)
            end = max(end, begin + size)
        yield dict(active), sum(hi - lo for lo, hi in active.values()), end


REQUESTS = [("p", 2), ("q", 4), ("r", 2), ("q", None), ("s", 5)]


if __name__ == "__main__":
    for reverse in (False, True):
        print("reverse", reverse, adjacent([3, 5, 7], reverse))
    for share in (False, True):
        print(
            "share bias", share, rows([[2, -1, 3], [0, 0, 0]], [1, 0, -2], share_bias=share)
        )
    for jobs in permutations([(2, 8), (6, 1)]):
        print(jobs, list(peaks(jobs)))
    for placements, live, end in first_fit(REQUESTS):
        print(placements, "live", live, "extent", end)
