"""Exact sparse examples and a few binary32 operations (round to nearest, ties to even)."""
import math
import struct


def bits(x):
    return struct.pack('>f', x).hex()


def rounded(x):
    return struct.unpack('>f', struct.pack('>f', x))[0]


def accumulate(xs):
    y = 0.
    for x in xs:
        y = rounded(y + rounded(x))
    return y


def choice(a):
    if not a or not a[0]:
        raise ValueError('nonempty real table required')
    shared = max(map(sum, zip(*a, strict=True)))
    separate = sum(map(max, a))
    common = set(range(len(a[0])))
    for row in a:
        m = max(row)
        common.intersection_update(i for i, x in enumerate(row) if x == m)
    return shared, separate, sorted(common)


if __name__ == '__main__':
    for a, b in [([1, 1], [1, -1]), ([1, 1], [1, 1]), ([1, 0], [0, 1])]:
        print(a, b, 'candidates', [j for j in range(2) if a[j] and b[j]],
              'sum', sum(x*y for x, y in zip(a, b)))
    print('one coordinate, two records', (2+3)**2, 2**2 + 3**2)
    w = [1, 2, 3]
    print('default 2', sum(x*y for x, y in zip([2, 5, 2], w)), 2*sum(w)+(5-2)*w[1])
    print('inf', rounded(7+rounded(0.*math.inf)), 'skip', 7)
    print('signed zero', bits(rounded(-0.+rounded(0.*1.))), 'skip', bits(-0.))
    v = 2**24
    print('order', [accumulate(xs) for xs in ([v, 0, -v, 1], [v, -v, 1], [v, 1, -v])])
    for a in [[[0, 2], [1, 1]], [[0, 1], [2, 1]], [[1, 0], [0, 1]], [[1, 1], [0, 1]]]:
        print('shared, separate, common', a, choice(a))
