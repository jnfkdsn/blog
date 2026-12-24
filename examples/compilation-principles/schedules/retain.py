"""Two passes. Compare the ability to request one score with fixed groups of columns."""
from matrix import example, reference
from tiles import blocks, tile


def scalar(n, score, keep, pair=False):
    """Save the first 'keep' scores in one of the destinations."""
    if type(n) is not int or type(keep) is not int or n <= 0 or not 0 <= keep <= n:
        raise ValueError("N > 0, 0 <= keep <= N")
    y = [None] * n
    t = [None] * n if pair else None
    saved = t if pair else y
    high = None
    for j in range(n):
        value = score(j)
        high = value if j == 0 else max(value, high)
        if j < keep:
            saved[j] = value
    for j in range(n):
        value = saved[j] if j < keep else score(j)
        if pair and j >= keep:
            t[j] = value
        y[j] = value - high
    return (y, t) if pair else y


def choose(n, width, capacity):
    """Maximize the number of saved columns. All full groups have equal length."""
    if (type(n) is not int or n <= 0 or type(capacity) is not int or capacity < 0
            or type(width) is not int or width <= 0):
        raise ValueError("positive N and width, nonnegative capacity")
    count, tail = divmod(n, width)
    full = min(count, capacity // width)
    selected = set(range(full))
    if tail and full*width + tail <= capacity:
        selected.add(count)
    return selected


def grouped(row, w, b, width, capacity):
    """Only cached whole groups survive the phase boundary. Output is write-once."""
    groups = list(blocks(len(b), width))
    selected = choose(len(b), width, capacity)
    calls, cache = [], {}

    def produce(q):
        calls.append(q)
        return tile(row, w, b, groups[q])

    def first_pass():
        high = None
        for q in range(len(groups)):
            values = produce(q)
            local = max(values)
            high = local if q == 0 else max(high, local)
            if q in selected:
                cache[q] = values
        return high

    high = first_pass()
    y = []
    for q in range(len(groups)):
        values = cache[q] if q in cache else produce(q)
        y.extend(v - high for v in values)
    return y, calls, sum(len(groups[q]) for q in calls)


if __name__ == "__main__":
    a, w, b = example()
    t = reference(a, w, b)[0]
    target = [v-max(t) for v in t]
    for keep in (0, 7, 8, 9, 16, 17):
        y, _, separate = grouped(a[0], w, b, 1, keep)
        y2, groups, work = grouped(a[0], w, b, 8, keep)
        borrowed = scalar(len(b), lambda j: tile(a[0], w, b, [j])[0], keep)
        assert borrowed == y == y2 == target
        print("budget", keep, "scalar", separate, "grouped", work,
              "saved", sorted(choose(len(b), 8, keep)), "calls", groups)
