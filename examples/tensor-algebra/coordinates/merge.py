"""从同一份贡献出发，比较不同更新、分段、合并与舍入。"""
from fractions import Fraction
from itertools import accumulate
import struct


def scatter(z, targets, values, *, add):
    out = list(z)
    for i, v in zip(targets, values, strict=True):
        if not 0 <= i < len(out):
            raise IndexError(i)
        if add:
            out[i] += v
        else:
            out[i] = v
    return out


def grouped(values, targets, size, identity):
    # + 对整数表示加法，对字符串表示按序拼接。
    return scatter([identity] * size, targets, values, add=True)


def digit_action(block):
    a, b = 1, 0
    for d in block:
        a, b = 10*a, 10*b + int(d)
    return a, b


def then(first, second):
    a, b = first
    c, d = second
    return c*a, c*b + d


def f32(x):
    return struct.unpack("!f", struct.pack("!f", x))[0]


def differences(exp):
    # 此处的输入与各步舍入前结果均为小整数，binary64 能精确表示。
    if exp not in range(24, 28):
        raise ValueError("实验的指数范围是 24 到 27")
    x, y, z = 1, 2**exp, 2
    d, e = f32(y-x), f32(z-y)
    return (y-x, z-y), (d, e), f32(d+e), f32(z-x)


def demo():
    for add in [False, True]:
        print("add" if add else "overwrite",
              scatter([10, 20, 30], [2, 0, 2], [4, 5, 6], add=add))

    cuts = [0, 2, 2, 5, 5]
    prefix = list(accumulate([3, 5, 7, 2, 4], initial=0))
    print("prefix", prefix, "segments", [prefix[j]-prefix[i] for i, j in zip(cuts, cuts[1:])])

    blocks = [[3, 5], [7], [1, 2, 4]]
    seeded = [sum(u, 10) for u in blocks]
    print("parts", seeded, "total", sum(seeded))
    contributions = [sum(u) for u in blocks]
    print("parts", contributions, "total", sum(contributions, 10))

    for left in [[2], [2, 2, 2]]:
        right = [8]
        pair = [Fraction(sum(u), len(u)) for u in (left, right)]
        print("means", *pair, "whole", Fraction(sum(left+right), len(left+right)))
    print("23 then 04", then(digit_action("23"), digit_action("04")))

    g, f = [0, 1, 0], [1, 1, 0]
    for values, identity in [([2, 3, 5], 0), (list("abc"), "")]:
        partial = grouped(values, g, 3, identity)
        rooms = grouped(partial, f, 2, identity)
        direct = grouped(values, [f[i] for i in g], 2, identity)
        print("sensors", partial, "rooms", rooms, "direct", direct)

    for exp in range(24, 28):
        exact, rounded, total, direct = differences(exp)
        print("exp", exp, "exact", exact, "rounded", rounded,
              "sum", total, "endpoints", direct)


if __name__ == "__main__":
    demo()
