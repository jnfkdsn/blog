"""Chapter 9. Counts describe this Python program, not machine instructions."""
X = [[2, -1, 3], [3, 0, -4]]
B = [1, 0, -2]


def evaluate(x, b, mode, pair=False):
    """Small exact integers. All calls return fresh lists. Trace logical work."""
    if not b or any(len(row) != len(b) for row in x):
        raise ValueError("need a positive width and one bias per column")
    events = []
    adds = 0

    def score(i, j):
        nonlocal adds
        adds += 1
        return x[i][j] + b[j]

    def table():
        return [[score(i, j) for j in range(len(b))] for i in range(len(x))]

    if mode == "split":
        events.append("add")
        t = table()
        events.append("max")
        m = [max(row) for row in t]
        events.append("subtract")
        y = [[v - m[i] for v in row] for i, row in enumerate(t)]
    elif mode == "together":
        events.append("G")
        t, y = [], []
        for i in range(len(x)):
            row = []
            for j in range(len(b)):
                v = score(i, j)
                high = v if j == 0 else max(high, v)
                row.append(v)
            y.append([v - high for v in row])
            if pair:
                t.append(row)
    elif mode == "copy":
        events.append("add")
        t = table()
        events.append("max")
        m = [max(row) for row in t]
        events.append("G")
        y = [[score(i, j) - m[i] for j in range(len(b))] for i in range(len(x))]
    else:
        raise ValueError(mode)
    return (y, t) if pair else y, events, adds


if __name__ == "__main__":
    for pair in (False, True):
        for mode in ("split", "together", "copy"):
            result, groups, count = evaluate(X, B, mode, pair)
            print(mode, groups, "adds", count, result)
