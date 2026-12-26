"""Integer intervals and congruences. None denotes bottom in either domain."""
from math import gcd, inf
from dataclasses import dataclass


def interval(l, u):
    return (l, u) if l <= u and l != inf and u != -inf else None


def join(a, b):
    if a is None or b is None:
        return b if a is None else a
    return min(a[0], b[0]), max(a[1], b[1])


def meet(a, b):
    if a is None or b is None:
        return None
    return interval(max(a[0], b[0]), min(a[1], b[1]))


def plus(a, b):
    if a is None or b is None:
        return None
    # Never promote an arbitrary-precision integer to a float.
    lo = -inf if a[0]==-inf or b[0]==-inf else a[0]+b[0]
    hi = inf if a[1]==inf or b[1]==inf else a[1]+b[1]
    return lo,hi


def times(a, b):
    if a is None or b is None:
        return None
    # Use only finite endpoints here.
    if any(type(v) is not int for v in a+b):
        raise ValueError("finite factors required")
    ps = [x*y for x in a for y in b]
    return min(ps), max(ps)


def widen(old, new, thresholds=()):
    if old is None or new is None:
        return join(old, new)
    thresholds = tuple(thresholds)
    lo, hi = old
    if new[0] < lo:
        lo = max((t for t in thresholds if t <= new[0]), default=-inf)
    if new[1] > hi:
        hi = min((t for t in thresholds if t >= new[1]), default=inf)
    return (lo, hi)


def narrow(old, new):
    if join(old, new) != old:
        raise ValueError("narrowing requires a post-solution")
    if new is None:
        return None
    return (new[0] if old[0] == -inf else old[0],
            new[1] if old[1] == inf else old[1])


@dataclass(frozen=True)
class Class:
    r: int
    m: int

    def __post_init__(self):
        if type(self.m) is not int or type(self.r) is not int or self.m < 0:
            raise ValueError("integer residue and nonnegative modulus required")
        if self.m:
            object.__setattr__(self, "r", self.r % self.m)

    def has(self, x):
        return (x-self.r) % self.m == 0 if self.m else x == self.r

    def affine(self, a, b):
        return Class(a*self.r+b, abs(a)*self.m)


def class_join(a, b):
    if a is None or b is None:
        return b if a is None else a
    return Class(a.r, gcd(a.m, b.m, a.r-b.r))


def class_meet(a, b):
    if a is None or b is None:
        return None
    if not a.m:
        return a if b.has(a.r) else None
    if not b.m:
        return b if a.has(b.r) else None
    d = gcd(a.m, b.m)
    if (a.r-b.r) % d:
        return None
    # A small, deliberately direct search through one common period.
    for k in range(b.m//d):
        v = a.r+k*a.m
        if b.has(v):
            return Class(v, a.m*(b.m//d))
    raise AssertionError("missing intersection")


def reduced(bounds, cls):
    if bounds is None or cls is None:
        return None
    l, u = bounds
    if cls.m == 0:
        return ((cls.r, cls.r), cls) if l <= cls.r <= u else None
    if l != -inf:
        l += (cls.r-l) % cls.m
    if u != inf:
        u -= (u-cls.r) % cls.m
    if l > u:
        return None
    return (l, u), (Class(l, 0) if l == u else cls)


def combine(x, y):
    if x is None or y is None:
        return y if x is None else x
    return reduced(join(x[0], y[0]), class_join(x[1], y[1]))


def restrict(x, bounds):
    return None if x is None else reduced(meet(x[0], bounds), x[1])


def increment(x, k):
    return None if x is None else reduced(plus(x[0], (k, k)), x[1].affine(1, k))
