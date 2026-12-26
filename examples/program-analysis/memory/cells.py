"""Single-slot pointer objects. Nothing in this file depends on toycc."""
from collections import Counter
from itertools import combinations, product

# (op, destination, source). A store writes through the first operand.
# A site label beginning with @ names all fresh objects from that site.
SAMPLES = {
    "fork": [("&", "p", "a"), ("&", "q", "b"), ("=", "r", "p"), ("=", "r", "q")],
    "late": [("&", "a", "b"), ("&", "s", "a"), ("=", "q", "s"), ("read", "x", "q")],
    "store": [("&", "a", "b"), ("&", "p", "a"), ("&", "y", "c"),
              ("write", "p", "y"), ("read", "x", "p")],
    "pending": [("=", "r", "p"), ("&", "r", "a"), ("&", "p", "b")],
    "empty": [("=", "r", "p"), ("&", "r", "a")],
    "cycle": [("&", "p", "a"), ("&", "q", "b"), ("=", "p", "q"),
              ("=", "q", "p"), ("&", "s", "p"), ("&", "t", "q")],
    "self": [("&", "p", "p"), ("read", "x", "p"), ("write", "x", "x")],
    "site": [("new", "p", "@S"), ("&", "v", "a"), ("write", "p", "v"),
             ("=", "q", "p"), ("new", "p", "@S"), ("&", "w", "b"),
             ("write", "p", "w"), ("read", "x", "q")],
}


def names(code):
    result = set()
    for op, x, y in code:
        if (op not in {"&", "=", "read", "write", "new"} or x.startswith("@")
                or (op == "new") != y.startswith("@") or "#" in x+y):
            raise ValueError("expected single-slot pointer statements and @site labels")
        result.update((x, y))
    return sorted(result)


def abstract(v):
    return v.split("#")[0]


def concrete(code):
    """Normal prefixes only. Reading uninitialized storage stops the trace."""
    code = tuple(code)
    mem = {x: None for x in names(code) if not x.startswith("@")}
    serial = Counter()
    for op, x, y in code:
        if op == "new":
            serial[y] += 1
            loc = y + "#" + str(serial[y])
            mem[loc] = None
            mem[x] = loc
        elif op == "&":
            mem[x] = y
        elif op == "=":
            if mem[y] is None:
                return
            mem[x] = mem[y]
        elif op == "read":
            if mem[y] is None or mem[mem[y]] is None:
                return
            mem[x] = mem[mem[y]]
        else:
            if mem[x] is None or mem[y] is None:
                return
            mem[mem[x]] = mem[y]
        yield mem.copy()


def collect(code):
    code = tuple(code)
    targets = {x: set() for x in names(code)}
    aliases = set()
    for mem in concrete(code):
        for x, y in mem.items():
            if y is not None:
                targets[abstract(x)].add(abstract(y))
        for a, b in combinations(sorted(mem), 2):
            if mem[a] is not None and mem[a] == mem[b]:
                aliases.add(tuple(sorted((abstract(a), abstract(b)))))
    return targets, aliases


def tiny():
    """Finite enumeration with an actual shared initialization."""
    xs = ("p", "q")
    seeds = [("&", x, y) for x in xs for y in (*xs, "a", "b")]
    other = [(op, x, y) for op, x, y in product(["=", "read", "write"], xs, xs)]
    for u, v in product((*xs, "a", "b"), repeat=2):
        for tail in product(seeds + other, repeat=2):
            yield [("&", "p", u), ("&", "q", v), *tail]
