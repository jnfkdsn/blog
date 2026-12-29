"""Two ways for a correct-looking answer to violate an interface. Standard library."""
from ctypes import c_float
from struct import pack


def f32(x):
    return c_float(x).value


def bits(x):
    return pack(">f", x).hex()


def arithmetic():
    # Both inputs and this particular exact product fit the host binary64.
    e = 2.0 ** -13
    a, b = f32(1 + e), f32(1 - e)
    rounded = f32(1 - f32(a * b))
    once = f32(1 - a * b)
    assert rounded == 0 and once == 2.0 ** -26
    print("rounded product", bits(rounded), "single rounding", bits(once))
    last = f32(f32(2.0**24 - 2.0**24) + 1)
    first = f32(f32(1 + 2.0**24) - 2.0**24)
    assert (last, first) == (1., 0.)
    print("bias last / first", last, first)
    x = -0.
    print("select / add +0", bits(0. if x < 0 else x), bits(f32(x + 0.)))


def observe(shared):
    c = [5., 8.]
    y = c if shared else list(c)
    assert c == y
    y[0] = -91.
    return c[0]


if __name__ == "__main__":
    arithmetic()
    assert (observe(False), observe(True)) == (5., -91.)
    print("after write: independent", observe(False), "shared", observe(True))
