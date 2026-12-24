"""Chapter 10. Count products with a supplied 3x3 kernel and supplied factors."""
from itertools import product


def compare(x, a, b, targets):
    targets = tuple(targets)  # Both algorithms must see the same requested cells.
    offsets = range(-1, 2)
    kernel = {(i, j): a[i + 1] * b[j + 1] for i, j in product(offsets, repeat=2)}
    multiplies = [0, 0]

    def mul(method, u, v):
        multiplies[method] += 1
        return u * v

    # Both methods count products at padded positions. No charges for the
    # supplied kernel or factors. Compute the whole horizontal pass only once.
    direct = {(p, q): sum(mul(0, k, x.get((p+i, q+j), 0))
                           for (i, j), k in kernel.items()) for p, q in targets}
    rows = {(p+i, q) for p, q in targets for i in offsets if (p+i, q) in x}
    temp = {(p, q): sum(mul(1, b[j+1], x.get((p, q+j), 0))
                         for j in offsets) for p, q in rows}
    factored = {(p, q): sum(mul(1, a[i+1], temp.get((p+i, q), 0))
                             for i in offsets) for p, q in targets}
    assert direct == factored
    return direct, temp, multiplies


if __name__ == "__main__":
    a, b = (2, -1, 3), (-2, 4, 5)
    x = {divmod(i, 3): i+1 for i in range(9)}
    center, middle, products = compare(x, a, b, [(1, 1)])
    assert center[1, 1] == 189 and [middle[i, 1] for i in range(3)] == [21, 42, 63]
    assert products == [9, 12]
    print("center only: horizontal 21,42,63 -> 189; direct / factored", products)
    image, _, products = compare(x, a, b, x.keys())
    assert image[1, 1] == center[1, 1] and products == [81, 54]
    print("all outputs:", list(image.values()), "direct / factored", products)
    # Every basis image exercises edge handling. Two non-symmetric filters
    # make an unintended reversal or transposition visible.
    count = 0
    for m, n in product(range(1, 5), repeat=2):
        pts = list(product(range(m), range(n)))
        for k in pts:
            for u, v in [(a, b), (b, a)]:
                unit = {pt: int(pt == k) for pt in pts}
                _, _, costs = compare(unit, u, v, pts)
                assert costs == [9*m*n, 6*m*n]
                count += 1
    print(count, "basis images with two filter orders")
