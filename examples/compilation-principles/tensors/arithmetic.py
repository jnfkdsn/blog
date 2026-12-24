"""Explicit binary32 rounding sites, on small, carefully chosen inputs."""
from math import inf, nan
from struct import pack, unpack


def f32(x):
    return unpack(">f", pack(">f", x))[0]


def bits(x):
    return pack(">f", x).hex()


def signed8(x):
    return (x + 128) % 256 - 128


def centered(row, offset=0):
    """Finite rows. Round each input, then each addition and subtraction."""
    scores = [f32(f32(x) + f32(offset)) for x in row]
    largest = max(scores)
    return scores, [f32(x - largest) for x in scores]


def add(a, b):
    return f32(f32(a) + f32(b))


def trees(a, b, c):
    return add(add(a, b), c), add(a, add(b, c))


if __name__ == "__main__":
    print("int8 input 100 and 2: narrow product", signed8(100 * 2), "wide product", 100 * 2)
    k = 2**24
    for n in range(k - 1, k + 5):
        print(n, "->", int(f32(n)), bits(f32(n)))
    for c in (0, k - 1, k):
        t, y = centered([0, 1], c)
        print("shift", c, "scores", t, "differences", y)
    print("two trees", trees(k, 1, -k))
    print("already rounded", f32(k + 1) - k, "before rounding", (k + 1) - k)
    print("rounded product then add", add(f32((1 + 2**-13) * (1 - 2**-13)), -1))
    print("one rounding", f32((1 + 2**-13) * (1 - 2**-13) - 1))
    print("zeros", bits(0.0), bits(-0.0), "inf-inf", inf - inf, "nan==nan", nan == nan)
    print("local absolute error", abs((1 + 2**-12) - 1), "after scaling", 2**12 * 2**-12)
