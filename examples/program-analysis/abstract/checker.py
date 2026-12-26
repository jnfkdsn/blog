"""Prove safety at R for the stride loop. This file never calls the solver.

An interval is [lower, upper] with null for an unbounded end. Extra entries
r, m restrict i to r + m Z (m > 0). [] means the empty set.
"""
import json
from pathlib import Path
import sys


def decode(a):
    if not isinstance(a, list) or len(a) not in (0, 2, 4):
        raise ValueError("expected [] or [lo, hi] or [lo, hi, r, m]")
    if not a:
        return 1, 0, 0, 1
    l, h = a[:2]
    r, m = a[2:] or (0, 1)
    if any(x is not None and type(x) is not int for x in (l, h)):
        raise ValueError("non-integer bound")
    if type(r) is not int or type(m) is not int or m <= 0:
        raise ValueError("residue and positive modulus required")
    return l, h, r, m


def member(i, a):
    l, h, r, m = a
    return (l is None or l <= i) and (h is None or i <= h) and (i-r) % m == 0


def choose(a, lower=None, upper=None):
    """One concrete point in a and an optional closed interval, or None."""
    l, h, r, m = a
    left = max((v for v in (lower, l) if v is not None), default=None)
    right = min((v for v in (upper, h) if v is not None), default=None)
    if left is not None:
        i = left + (r-left) % m
    elif right is not None:
        i = right - (right-r) % m
    else:
        i = r
    return i if right is None or i <= right else None


def violation(pre, post, shift=0, lower=None, upper=None):
    """An enabled i in pre with i+shift outside post, or None if all pass."""
    l, h, _, _ = post
    if l is not None:
        end = l-shift-1
        v = choose(pre, lower, end if upper is None else min(end, upper))
        if v is not None:
            return v
    if h is not None:
        start = h-shift+1
        v = choose(pre, start if lower is None else max(start, lower), upper)
        if v is not None:
            return v
    # Bounds hold throughout. For residues it suffices to check any point and
    # an adjacent point when there is one: their difference is the source step.
    v = choose(pre, lower, upper)
    if v is None:
        return None
    m = pre[3]
    for i in (v, v+m, v-m):
        if (lower is None or i >= lower) and (upper is None or i <= upper):
            if member(i, pre) and not member(i+shift, post):
                return i
    return None


def check(cert):
    if not isinstance(cert, dict) or set(cert) != {"H", "B", "R"}:
        raise ValueError("supply exactly H, B, R")
    head, body, read = [decode(cert[k]) for k in ("H", "B", "R")]
    errors = []
    if not member(0, head):
        errors.append("E->H missing 0")
    for edge, src, dst, shift, lo, hi in [
        ("H->B", head, body, 0, None, 9),
        ("B->H", body, head, 4, None, None),
        ("H->R", head, read, 0, 10, None),
        ("R->bounds", read, decode([0, 12]), 0, None, None)
    ]:
        i = violation(src, dst, shift, lo, hi)
        if i is not None:
            errors.append(f"{edge} i={i} gives {i+shift}")
    return errors


def report(name, cert):
    errors = check(cert)
    print(name, " | ".join(errors) if errors else "proved")
    return not errors


if __name__ == "__main__":
    if sys.argv[1:]:
        p = Path(sys.argv[1])
        ok = report(p.name, json.loads(p.read_text(encoding="utf8")))
        sys.exit(0 if ok else 1)
    for p in sorted(Path(__file__).with_name("inputs").glob("*.json")):
        report(p.name, json.loads(p.read_text(encoding="utf8")))
