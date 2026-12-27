"""A counting sort on route IDs. No third-party dependencies."""
import itertools
import math
import random
import struct


def up(n, block):
    return (n + block - 1) // block * block


def place(ids, experts, block, scatter_order=None):
    flat = list(itertools.chain.from_iterable(ids))
    R = len(flat)
    count = [0] * experts
    for e in flat:
        assert 0 <= e < experts
        count[e] += 1
    sizes = [up(n, block) for n in count]
    base = list(itertools.accumulate(sizes, initial=0))
    cursor = base[:-1]
    order = [R] * base[-1]
    inverse = [-1] * R
    for r in range(R) if scatter_order is None else scatter_order:
        e = flat[r]
        p = cursor[e]
        cursor[e] += 1
        order[p], inverse[r] = r, p
    for e, n in enumerate(count):
        assert cursor[e] == base[e] + n
        assert all(flat[r] == e for r in order[base[e]:cursor[e]])
        assert all(r == R for r in order[cursor[e]:base[e+1]])
    assert all(p >= 0 and order[p] == r for r, p in enumerate(inverse))
    return count, base, order, inverse


def run(ids, E, B, reverse=False):
    T, k = len(ids), len(ids[0])
    count, base, order, inv = place(ids, E, B, reversed(range(T*k)) if reverse else None)
    # Tags preserve both identities. Reading any padding contaminates the result.
    f = lambda t, e: 100*(t+1) + e
    weight = [(k-j)*2/(k*(k+1)) for j in range(k)]
    packed = [math.nan] * len(order)
    for e, n in enumerate(count):
        for p in range(base[e], base[e]+n):
            packed[p] = f(order[p]//k, e)
    y = [sum(weight[j]*packed[inv[t*k+j]] for j in range(k)) for t in range(T)]
    assert y == [sum(weight[j]*f(t, e) for j, e in enumerate(row)) for t, row in enumerate(ids)]
    return dict(count=count, base=base, order=order, inverse=inv, y=y)


if __name__ == "__main__":
    ids = [[3, 0], [2, 3], [0, 4], [3, 4], [3, 0]]
    for reverse in (False, True):
        print(run(ids, 5, 4, reverse))
    rng = random.Random(791)
    for _ in range(500):
        E = rng.randint(1, 32)
        k = rng.randint(1, min(8, E))
        ids = [rng.sample(range(E), k) for _ in range(rng.randint(1, 90))]
        b = rng.choice([1, 3, 4, 32])
        assert run(ids, E, b)['y'] == run(ids, E, b, True)['y']
    print("500 random route tables checked")
    def single(x):
        return struct.unpack("f", struct.pack("f", x))[0]
    a = 2**25
    print("FP32 left folds", single(single(a - a) + 1), single(single(a + 1) - a))
