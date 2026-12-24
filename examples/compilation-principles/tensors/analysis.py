"""Acyclic integer program. Compute reachable branches before discarding correlations."""
from dataclasses import dataclass
from arithmetic import centered, f32

# Return (product width, bias length) at each branch.
LEAVES = ((8, 1), (4, 4), (8, 4))


def choose(s):
    if s < 1:
        return LEAVES[0]
    if s < 2:
        return LEAVES[1]
    return LEAVES[2]


@dataclass(frozen=True)
class Interval:
    lo: int
    hi: int

    def __post_init__(self):
        if type(self.lo) is not int or type(self.hi) is not int or self.lo > self.hi:
            raise ValueError("expected a nonempty integer interval")

    def split(self, k):
        less = Interval(self.lo, min(k - 1, self.hi)) if self.lo < k else None
        rest = Interval(max(k, self.lo), self.hi) if self.hi >= k else None
        return less, rest

    def merge(self, other):
        return Interval(min(self.lo, other.lo), max(self.hi, other.hi))

    def add(self, other):
        return Interval(self.lo + other.lo, self.hi + other.hi)


def analyze(entry):
    """None represents an unreachable point. Keep a witness for each nonempty leaf."""
    left, rest = entry.split(1)
    mid, right = rest.split(2) if rest else (None, None)
    return [(leaf, bounds) for leaf, bounds in zip(LEAVES, (left, mid, right)) if bounds]


def box(paths):
    return tuple(Interval(min(axis), max(axis)) for axis in zip(*(pair for pair, _ in paths)))


def fits(n, p):
    return p == 1 or p == n


def allows_elision(x, c, *, expose_t=False):
    """Sufficient for a nonempty row, integral inputs, finite f32, numeric equality."""
    t = x.add(c)
    bound = 2**24
    return (not expose_t and
            all(-bound <= v.lo and v.hi <= bound for v in (x, c, t)) and
            x.hi - x.lo <= bound)


def plan(x, c, *, expose_t=False):
    """Specialize one known pattern. The intervals describe integers at its entry."""
    if not all(-(2**24) <= iv.lo and iv.hi <= 2**24 for iv in (x, c)):
        raise ValueError("this experiment takes exactly representable small integers")
    omit = allows_elision(x, c, expose_t=expose_t)

    def call(row, offset):
        row = tuple(row)
        if not row or any(type(v) is not int or not x.lo <= v <= x.hi for v in row):
            raise ValueError("expected a nonempty row of integers in the promised interval")
        if type(offset) is not int or not c.lo <= offset <= c.hi:
            raise ValueError("expected a shared integer inside the promised interval")
        if omit:
            largest = max(row)
            return [f32(v - largest) for v in row]
        scores, differences = centered(row, offset)
        return (differences, scores) if expose_t else differences

    return ("subtract only" if omit else "keep addition"), call


def addresses(start, count, step):
    return {start + k * step for k in range(count)}


def update(base, target, *, snapshot=False):
    """Assign base[2*i] + 10 to base[2*i+target] for i=0,1,2,3."""
    read = list(base) if snapshot else base
    for i in range(4):
        base[2*i + target] = read[2*i] + 10
    return base


if __name__ == "__main__":
    for hi in (1, 2):
        paths = analyze(Interval(0, hi))
        print(f"s in [0,{hi}] pairs", [pair for pair, _ in paths])
        print("box N,P", box(paths))
        print("invalid witnesses", [iv.lo for pair, iv in paths if not fits(*pair)])
    for target in (1, 2):
        print("target", target, "intersection", sorted(addresses(0, 4, 2) & addresses(target, 4, 2)))
        for copy in (True, False):
            print("snapshot" if copy else "in order", update(list(range(10)), target, snapshot=copy))
    for v in (2**24 - 1, 2**24, -(2**24)):
        action, run = plan(Interval(0, 1), Interval(v, v))
        print("offset", v, "plan", action, "result", run([0, 1], v))
    k = 2**24
    print("unsafe rounded upper bound", f32(k + 1) <= k, "correct integer test", k + 1 <= k)
    print("if incorrectly removed", centered([0, 1])[1], "source", centered([0, 1], k)[1])
    x1, c1 = Interval(0, 1), Interval(-k, -k)
    x2, c2 = Interval(-1, 0), Interval(k, k)
    print("before merge", allows_elision(x1, c1), allows_elision(x2, c2))
    print("after merge", allows_elision(x1.merge(x2), c1.merge(c2)))
    print("also return t", allows_elision(Interval(0, 1), Interval(3, 3), expose_t=True))
