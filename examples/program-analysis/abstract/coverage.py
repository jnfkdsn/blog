"""Chapter 6. Use a tiny universe to test the two directions of the adjunction."""
from itertools import combinations, product
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "dataflow"))
from cfg import load
from equations import Constants, System, worklist


def subsets(universe):
    for size in range(len(universe)+1):
        for values in combinations(universe, size):
            yield frozenset(values)


def hull(s):
    return (min(s), max(s)) if s else None


def gamma(a):
    return set() if a is None else set(range(a[0], a[1]+1))


def below(a, b):
    return a is None or (b is not None and b[0] <= a[0] and a[1] <= b[1])


def mul(a, b):
    if a is None or b is None:
        return None
    if a == 0 or b == 0:
        return 0
    if a == "?" or b == "?":
        return "?"
    return a * b


def boxes():
    x = {0, 1}
    copied = {(v, v) for v in x}
    independent = set(product(gamma(hull(x)), repeat=2))
    return copied, independent


if __name__ == "__main__":
    domain = list(subsets(range(4)))
    intervals = {hull(s) for s in domain}
    for s, a in product(domain, intervals):
        if below(hull(s), a) != (s <= gamma(a)):
            raise ValueError((s, a))
    print("interval coverage pairs", len(domain)*len(intervals))
    g = load("zero")
    old = worklist(System(g, Constants(g))).values["E"]["z"]
    print("zero: old", old, "new", mul("?", 0), "empty", mul(None, 0))
    for s in boxes():
        print(sorted(s), "difference hull", hull({x-y for x, y in s}))
