"""Positive-width, valid, ordinary accesses within an allocation lifetime."""
from dataclasses import dataclass


@dataclass(frozen=True, order=True)
class Span:
    obj: str
    start: int
    width: int

    def __post_init__(self):
        if self.start < 0 or self.width <= 0 or not self.obj:
            raise ValueError("need a nonempty region within a live object")

    @property
    def end(self):
        return self.start + self.width

    @property
    def unique(self):
        return not self.obj.startswith("@")  # @S may stand for several instances


def stable(*groups):
    """Snapshot finite alternatives at the query boundary, including shared iterators."""
    saved = {}
    for xs in groups:
        if id(xs) not in saved:
            saved[id(xs)] = None if xs is None else tuple(xs)
    return tuple(saved[id(xs)] for xs in groups)


def alternatives(targets, offsets, width):
    """None means unknown. An empty tuple means no such effect."""
    if targets is None or offsets is None:
        return None
    starts = tuple(offsets)
    return tuple(Span(t, i, width) for t in sorted(targets) for i in starts)


def intersects(a, b):
    return a.obj == b.obj and max(a.start, b.start) < min(a.end, b.end)


def classify(xs, ys):
    xs, ys = stable(xs, ys)
    if xs == () or ys == ():
        return "Empty"
    if xs is None or ys is None:
        return "MayAlias"
    kinds = set()
    for x in xs:
        for y in ys:
            if not intersects(x, y):
                kinds.add("NoAlias")
            elif not x.unique:
                kinds.add("MayAlias")
            elif x.start == y.start:
                kinds.add("MustAlias")
            else:
                kinds.add("PartialAlias")
    return next(iter(kinds)) if len(kinds) == 1 else "MayAlias"


def disjoint(xs, ys):
    return classify(xs, ys) in {"NoAlias", "Empty"}


def exact(xs, ys):
    xs, ys = stable(xs, ys)
    # Forwarding in this model requires one fixed address and byte width.
    return bool(xs) and len(xs) == 1 and xs == ys and xs[0].unique


def modref(reads, writes, query):
    reads, writes, query = stable(reads, writes, query)
    r = not disjoint(reads, query)
    w = not disjoint(writes, query)
    return ("Mod" if w else "") + ("Ref" if r else "") or "NoModRef"


def offsets(area, effects):
    """Possible byte indices of area touched by any alternative."""
    if effects is None:
        return set(range(area.width))
    return {i for s in effects if intersects(s, area) for i in range(area.width)
            if s.start <= area.start+i < s.end}


def killed(area, choices):
    """A total store executes exactly one alternative. Calls use no such rule."""
    choices, = stable(choices)
    if not choices or not area.unique:
        return set()
    return set.intersection(*(offsets(area, (s,)) for s in choices))
