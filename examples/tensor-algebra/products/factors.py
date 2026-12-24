"""Exact pivot test and operation-by-operation single precision on small examples."""
from fractions import Fraction
from struct import pack, unpack


def split(kernel):
    if not kernel or not kernel[0] or any(len(row) != len(kernel[0]) for row in kernel):
        raise ValueError("expected a nonempty rectangle")
    for i, row in enumerate(kernel):
        for j, p in enumerate(row):
            if p:
                a = [r[j] for r in kernel]
                b = [Fraction(x, p) for x in row]
                if all(x*y == kernel[r][c] for r, x in enumerate(a) for c, y in enumerate(b)):
                    return a, b
                return None
    return [0]*len(kernel), [0]*len(kernel[0])


def f32(x):
    return unpack('f', pack('f', x))[0]


def sums(v):
    a, b, c, d = map(f32, (v, 0, -v, 1))
    return f32(f32(f32(a+b)+c)+d), f32(f32(a+b)+f32(c+d))


def multiply(a, b, c, d, cast=int):
    a, b, c, d = map(cast, (a, b, c, d))
    p, q = cast(a*c), cast(b*d)
    r = cast(cast(a+b)*cast(c+d))
    return (cast(p-q), cast(cast(a*d)+cast(b*c))), (cast(p-q), cast(cast(r-p)-q))


if __name__ == '__main__':
    for z in [15, 16]:
        print('last', z, 'factors', split([[-4, 8, 10], [2, -4, -5], [-6, 12, z]]))
    for v in [2**24, -(2**24)]:
        print('first', v, 'direct, by rows', sums(v))
    for cast in [int, f32]:
        print(cast.__name__, 'direct, three products', multiply(2**24, 1, 2**24, 1, cast))
