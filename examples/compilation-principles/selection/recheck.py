"""Equal output lengths can hide changed decisions. Then try losing the output."""
import math
from struct import pack, unpack

from compact import serial


def f32(x):
    return unpack("=f", pack("=f", x))[0]


def main():
    x = [8, 4, 8]
    a, b = [1, 1, 0], [0, 1, 1]
    print("same count", sum(a), sum(b), "records", serial(x, a), serial(x, b))
    c, d = [1, 0, 0], [0, 0, 1]
    print("same value", serial(x, c), serial(x, d))
    p, q, r = 2**24, 1, -(2**24)
    print("ordered FP32", f32(f32(p + q) + r), "regrouped", f32(p + f32(q + r)))
    skip = [3.0, float("nan"), 2.0]
    take = [1, 0, 1]
    print("branch", sum(v for _, v in serial(skip, take)),
          "multiply is NaN", math.isnan(sum(v * b for v, b in zip(skip, take))))


if __name__ == "__main__":
    main()
