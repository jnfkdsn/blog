"""One IDE calculation, not a general IDE solver. Information ordered by inclusion."""
from itertools import product

BOT, TOP = "-", "?"
DOMAIN = (BOT, 0, 1, 2, 3, TOP)


def join(x, y):
    if x == BOT or x == y:
        return y
    return x if y == BOT else TOP


def lift(f):
    # Preserving TOP is exact for the permutations below. Test distributivity separately.
    return {x: x if x in (BOT, TOP) else f(x) % 4 for x in DOMAIN}


def then(f, g):
    return {x: g[f[x]] for x in DOMAIN}


def merge(f, g):
    return {x: join(f[x], g[x]) for x in DOMAIN}


def distributive(f):
    return all(f[join(x, y)] == join(f[x], f[y]) for x, y in product(DOMAIN, repeat=2))


def branches():
    inc = lift(lambda x: x+1)
    reflected = lift(lambda x: 1-x)
    summary = merge(inc, reflected)
    whole = then(then(inc, summary), inc)
    return {"argument": inc, "left": inc, "right": reflected,
            "summary": summary, "whole": whole}


if __name__ == "__main__":
    print("input", *DOMAIN)
    for name, f in branches().items():
        print(name, *f.values(), "distributes", distributive(f))
    parity = lift(lambda x: x % 2)
    print("parity with ? -> ?", "distributes", distributive(parity),
          "on 0,2", parity[join(0, 2)], join(parity[0], parity[2]))
