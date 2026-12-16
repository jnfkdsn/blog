"""Count explicit element transfers in a two-level model. No cache or timing model."""
from collections import Counter


def blocks(n, step):
    for base in range(0, n, step):
        yield range(base, min(n, base + step))


def simulate(bm, bn, bk, *, spill=False, m=5, n=7, k=3):
    if min(bm, bn, bk, m, n, k) <= 0:
        raise ValueError("sizes must be positive")
    moves = Counter()
    output, peak = {}, 0
    for rows in blocks(m, bm):
        for cols in blocks(n, bn):
            tile = {(i, j): 0 for i in rows for j in cols}
            for inner in blocks(k, bk):
                if spill and inner.start:
                    tile = {p: output[p] for p in tile}
                    moves["read C"] += len(tile)
                # Same values and k order as check_tiles in loop_optimization/check.c.
                a = {(i, t): i + t + 1 for i in rows for t in inner}
                b = {(t, j): 2*t + j + 1 for t in inner for j in cols}
                moves["read A"] += len(a)
                moves["read B"] += len(b)
                peak = max(peak, len(a) + len(b) + len(tile))
                for i in rows:
                    for t in inner:
                        for j in cols:
                            tile[i, j] += a[i, t] * b[t, j]
                            moves["MAC"] += 1
                if spill or inner.stop == k:
                    output.update(tile)
                    moves["write C"] += len(tile)
    return output, moves, peak


if __name__ == "__main__":
    for bm, bn, bk, spill in ((1, 1, 2, False), (2, 3, 2, False), (2, 4, 2, False),
                              (2, 3, 1, False), (2, 3, 2, True)):
        result, moves, peak = simulate(bm, bn, bk, spill=spill)
        transfers = [moves[key] for key in ("read A", "read B", "read C", "write C")]
        print(bm, bn, bk, "spill" if spill else "keep", transfers,
              "total", sum(transfers), "peak", peak, "MAC", moves["MAC"], "C[4,6]", result[4, 6])
