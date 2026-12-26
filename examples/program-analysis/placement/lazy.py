"""Node-entry lazy code motion on a normalized graph. Compare the four
predicates of Knoop, Rüthing and Steffen (PLDI 1992, Sec. 3–4).
"""
from sites import Plan


def fixed(g, greatest, rule):
    """One simultaneous sweep at a time, retaining the changes for inspection."""
    old = set(g.code) if greatest else set()
    changes = []
    while True:
        new = {b for b in g.code if rule(b, old)}
        if old == new:
            return new, changes
        changes.append(sorted(new ^ old))
        old = new


def solve(g):
    u, k, pred, succ = g.use, g.kill, g.pred, g.succ
    trace = {}

    # Ordinary input availability is useful for comparison. It does not
    # account for the new opportunities created by earlier insertions.
    av, trace["av"] = fixed(g, True, lambda b, a:
        b != "A" and all(p in u or p not in k and p in a for p in pred[b]))
    down, trace["down"] = fixed(g, True, lambda b, d:
        b in u or (b not in k and bool(succ[b]) and all(s in d for s in succ[b])))
    early, trace["early"] = fixed(g, False, lambda b, e:
        b == "A" or any(p in k or p not in down and p in e for p in pred[b]))
    first = down & early
    delay, trace["delay"] = fixed(g, True, lambda b, d:
        b in first or b != "A" and all(p in d and p not in u for p in pred[b]))
    latest = {b for b in delay if b in u or any(s not in delay for s in succ[b])}
    isolated, trace["isolated"] = fixed(g, True, lambda b, i:
        all(s in latest or s not in u and s in i for s in succ[b]))
    facts = dict(av=av, down=down, early=early, first=first,
                 delay=delay, latest=latest, isolated=isolated)
    return Plan(latest - isolated, u - (latest & isolated)), facts, trace
