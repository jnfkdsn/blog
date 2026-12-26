"""A finite language of four-bit KnownBits multiplication rules.

Inputs denote independent words. Every candidate yields a Bits result.
Functions here never read a concrete enumeration or the oracle.
"""
from dataclasses import dataclass
from itertools import combinations_with_replacement as pairs
from support import Bits, add

W, MASK = 4, 15
UNKNOWN = Bits(0, 0)
ZERO = Bits(MASK, 0)


def trailing(m):
    return (m & -m).bit_length() - 1 if m else W


def bounds(x):
    return x.one, MASK ^ x.zero


def prefix(value, k):
    mask = (1 << min(W, k)) - 1
    return Bits(~value & mask, value & mask)


def interval(a, b, use_min):
    lo = a.one*b.one if use_min else 0
    hi = (MASK ^ a.zero)*(MASK ^ b.zero)
    if lo >> W != hi >> W:
        return UNKNOWN
    # Common high bits of every integer between these endpoints.
    free = (1 << (lo ^ hi).bit_length()) - 1
    fixed = MASK ^ free
    return Bits(~lo & fixed, lo & fixed)


def partials(a, b):
    """Form four shifted summands from b's bits. Forget inter-summand sharing."""
    acc = ZERO
    for k in range(W):
        bit = 1 << k
        if b.zero & bit:
            continue
        term = a.shl(k)
        if not b.one & bit:
            term = term.join(ZERO)
        acc = add(acc, term)
    return acc


@dataclass(frozen=True)
class Rule:
    op: str
    args: tuple = ()

    def __str__(self):
        if self.op == "low":
            l, r = self.args
            return f"low(min({l[0]}+{l[1]},{r[0]}+{r[1]}))"
        return " ".join(map(str, (self.op, *self.args)))

    def __call__(self, a, b):
        if a.width != W or b.width != W:
            raise ValueError("the grammar is only for i4")
        if self.op == "low":
            terms = {"0": 0, "1": 1,
                     "p": trailing(MASK ^ (a.one | a.zero)),
                     "q": trailing(MASK ^ (b.one | b.zero)),
                     "s": trailing(MASK ^ a.zero), "t": trailing(MASK ^ b.zero)}
            k = min(terms[x] + terms[y] for x, y in self.args)
            return prefix(a.one*b.one, k)
        if self.op in ("upper", "interval"):
            return interval(a, b, self.op == "interval")
        if self.op == "add":
            return partials(a, b) if self.args[0] == "ab" else partials(b, a)
        if self.op == "shift":
            side, k, test = self.args
            x, y = (a, b) if side == "ab" else (b, a)
            lo, hi = bounds(y)
            scale = 1 << k
            if test == "always":
                ok = True
            elif test == "min":
                ok = lo == scale
            elif test == "max":
                ok = hi == scale
            elif test == "constant":
                ok = lo == hi == scale
            elif test == "residue":
                n = W - trailing(MASK ^ x.zero)
                mask = (1 << n) - 1
                ok = (lo & mask) == (hi & mask) == (scale & mask)
            else:
                raise ValueError(test)
            return x.shl(k) if ok else UNKNOWN
        raise ValueError(self.op)


def grammar():
    sums = tuple(pairs("01pqst", 2))
    for choices in pairs(sums, 2):
        yield Rule("low", choices)
    for side in ("ab", "ba"):
        for k in range(W):
            for test in ("always", "min", "max", "constant", "residue"):
                yield Rule("shift", (side, k, test))
    yield Rule("upper")
    yield Rule("interval")
    yield Rule("add", ("ab",))
    yield Rule("add", ("ba",))


def combined(rules, a, b):
    result = UNKNOWN
    for rule in rules:
        result = result.meet(rule(a, b))
        if result is None:
            raise ValueError("conflicting masks")
    return result
