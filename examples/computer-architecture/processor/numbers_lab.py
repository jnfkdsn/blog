"""Bit vectors, exact small-format values, and the arithmetic controls of the lab."""
from fractions import Fraction as F
from itertools import product
from struct import pack, unpack


def signed(raw, w):
    return raw if raw < 1 << (w-1) else raw - (1 << w)


def prefix(a, b, w):
    """Traverse from low to high bits. Return (G,P) for each prefix."""
    g, p = 0, 1
    for i in range(w):
        x, y = (a >> i) & 1, (b >> i) & 1
        g, p = (x & y) | ((x ^ y) & g), (x ^ y) & p
        yield g, p


def multiply(a, b, w):
    p, u, v = 0, a, b
    yield p, u, v
    for _ in range(w):
        p, u, v = p + u*(v & 1), u << 1, v >> 1
        yield p, u, v


def finite(raw):
    """Magnitude in the teaching format: 3 exponent bits, bias 3, 3 fraction bits."""
    e, f = divmod(raw, 8)
    if not 0 <= e < 7:
        raise ValueError("finite magnitudes only")
    return F(f, 32) if e == 0 else F(8+f, 8) * F(2)**(e-3)


def nearest(x):
    """Exact reference for nonnegative finite *results* only."""
    if not 0 <= x < F(31, 2):
        raise ValueError("outside the positive finite rounding range")
    return min(range(56), key=lambda i: (abs(finite(i)-x), i & 1))


def f32(x):
    return unpack("<f", pack("<f", x))[0]


def check():
    data = bytes.fromhex('34 12 00 80')
    print("little / big:", *(hex(int.from_bytes(data, o)) for o in ('little','big')))
    bad, carries = 0, 0
    for a,b in product(range(16), repeat=2):
        x,y = signed(a,4), signed(b,4)
        d = signed((a-b) % 16,4)
        ov = not -8 <= x-y <= 7
        bad += (d < 0) != (x < y)
        if ((d < 0) != ov) != (x < y):
            raise AssertionError((x, y, d))
        for cin in (0,1):
            for i,(g,p) in enumerate(prefix(a,b,4),1):
                mask = (1 << i)-1
                if g | (p & cin) != ((a & mask)+(b & mask)+cin) >> i:
                    raise AssertionError((a,b,i,cin))
                carries += 1
        for p,u,v in multiply(a,b,4):
            if p+u*v != a*b:
                raise AssertionError((a,b,p,u,v))
    print("4 bits: 256 pairs, sign alone wrong", bad, "prefix checks", carries)
    print("13 x 11 (p,u,v):", *multiply(13,11,4))
    for i in range(55):
        a,b = finite(i),finite(i+1)
        if not a < b or nearest((a+b)/2) != i+(i & 1):
            raise AssertionError(i)
    for x in [F(17,16),F(19,16),F(59,32),F(31,16)]:
        print(x, "->", finite(nearest(x)))
    # Exact for these operands only: both intermediates need fewer than 53 bits.
    a,b = 1+2**-13,1-2**-13
    separate, fused = f32(f32(a*b)-1), f32(a*b-1)
    if (a,b,a*b,separate,fused) != (f32(a),f32(b),1-2**-26,0,-2**-26):
        raise AssertionError("rounding control")
    print("binary32: separate", separate, "one rounding", fused)


if __name__ == '__main__':
    check()
