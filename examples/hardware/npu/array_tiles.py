"""Compare payload crossing the edge of a 2x2 teaching array.

One tile remains resident across products. Nonresident tiles enter each time.
OS sends complete results. For WS and IS an external accumulator combines
the partial tiles. Counts exclude traffic inside that accumulator.
"""
from itertools import product

A = [[1, 2, 0, 1], [3, 4, 1, -1], [2, 0, 1, 2], [-1, 2, 2, 1]]
B = [[5, 6, 3, 1], [7, 8, 1, 0], [2, 0, 4, 2], [3, 1, 2, 1]]


def extract(x, row, col):
    return [r[2 * col:2 * col + 2] for r in x[2 * row:2 * row + 2]]


def add_product(a, b, c):
    for i, j, k in product(range(2), repeat=3):
        c[i][j] += a[i][k] * b[k][j]


def schedule(mode, rows, cols, depth):
    # (output row tile, output column tile, reduction tile)
    indices = product(range(rows), range(cols), range(depth))
    keys = {"OS": (0, 1, 2), "WS": (2, 1, 0), "IS": (0, 2, 1)}
    return sorted(indices, key=lambda x: tuple(x[axis] for axis in keys[mode]))


def simulate(mode, m, n, k, verbose=False, finish_row_first=False):
    rows, cols, depth = m // 2, n // 2, k // 2
    assert m in (2, 4) and n in (2, 4) and k in (2, 4)
    result = [[0] * n for _ in range(m)]
    a_in = b_in = c_out = 0
    # Changing the visit order does not change which operand the PEs keep.
    order = "OS" if finish_row_first else mode
    last_a = last_b = None
    pending = set()
    peak = 0
    for i, j, p in schedule(order, rows, cols, depth):
        load_a = mode != "IS" or last_a != (i, p)
        load_b = mode != "WS" or last_b != (p, j)
        last_a, last_b = (i, p), (p, j)
        if load_a:
            a = extract(A, i, p)
            a_in += 4
        if load_b:
            b = extract(B, p, j)
            b_in += 4
        if mode != "OS" or p == 0:
            c = [[0, 0], [0, 0]]
        add_product(a, b, c)
        send = mode != "OS" or p == depth - 1
        if send:
            c_out += 4
            # Count unfinished output tiles between steps. Drain a finished
            # result immediately. No spill or reload across this boundary.
            if p < depth - 1:
                pending.add((i, j))
            else:
                pending.discard((i, j))
            peak = max(peak, len(pending) * 4 * 4)
            for r, s in product(range(2), repeat=2):
                result[2 * i + r][2 * j + s] += c[r][s]
        if verbose:
            print(f"  (i,j,p)={i,j,p}: A {'load' if load_a else 'keep'}, "
                  f"B {'load' if load_b else 'keep'}, "
                  f"{'send' if send else 'keep'} {c}")
    direct = [[sum(A[i][p] * B[p][j] for p in range(k))
               for j in range(n)] for i in range(m)]
    assert result == direct and not pending
    return (a_in, b_in, c_out), result[1][0], peak


if __name__ == "__main__":
    for m, n, k in product((2, 4), repeat=3):
        print("M, N, K =", m, n, k, "| MAC =", m * n * k)
        for mode in ("OS", "WS", "IS"):
            counts, value, peak = simulate(mode, m, n, k, verbose=(m, n, k) == (4, 2, 4))
            # Independent formulas for A in, B in and partial/final sums out.
            per_product = m * n * k // 2  # (m/2)*(n/2)*(k/2) tiles of 4 elements
            assert counts == (m * k if mode == "IS" else per_product,
                              k * n if mode == "WS" else per_product,
                              m * n if mode == "OS" else per_product)
            a_in, b_in, c_out = counts
            size = 2 * (a_in + b_in) + 4 * c_out
            print(f"{mode}: elements={counts}, {size} bytes, C[1,0]={value}, "
                  f"pending outside the array: {peak} bytes")

    print("WS, M=4, N=2, K=4, finish one output tile before the next")
    counts, value, peak = simulate("WS", 4, 2, 4, verbose=True, finish_row_first=True)
    assert (counts, value, peak) == ((16, 16, 16), 42, 16)
    assert simulate("WS", 4, 2, 4) == ((16, 8, 16), 42, 32)
    print("elements:", counts, "pending outside the array:", peak, "bytes")
