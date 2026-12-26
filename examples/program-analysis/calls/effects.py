"""May read/write elements on any prefix. None is unknown memory, not an empty set.

This model has only fixed views of i32, no pointer-valued cells, and the
scalar-only outside operation. Non-parameter address bases lose precision.
"""
from inputs import compile_files, components, locations, writers


def merge(a, b):
    return None if a is None or b is None else a | b


def relative(fn, mode, base, index):
    args = list(fn.params)
    if base not in args or fn.params[base] != "[i32]":
        return None
    offset = index if type(index) is int else "*"
    return frozenset([(mode, args.index(base), offset)])


def local(fn, body):
    result, calls = frozenset(), []
    points = locations(body)
    for block in body.graph.values():
        for op, *args in block:
            if op == "invoke":
                calls.append((args[1], tuple(args[2:])))
            elif op in ("load", "store"):
                load = op == "load"
                address = args[1] if load else args[0]
                loc = points.get(address)
                item = relative(fn, "R" if load else "W", *loc) if loc else None
                result = merge(result, item)
    return result, calls


def rename(fn, args, effect):
    if effect is None:
        return None
    result = frozenset()
    for mode, pos, index in effect:
        result = merge(result, relative(fn, mode, args[pos], index))
    return result


def solve(functions, bodies, contracts=None):
    """Contracts are trusted, complete upper bounds for the given signatures."""
    info = {f: frozenset(rows) for f, rows in (contracts or {}).items()}
    for f, items in info.items():
        if f not in functions or f in bodies:
            raise ValueError("expect an omitted function of this module")
        for mode, pos, idx in items:
            if (mode not in ("R", "W") or type(pos) is not int or pos < 0
                    or pos >= len(functions[f].params) or list(functions[f].params.values())[pos] != "[i32]"
                    or not (idx == "*" or type(idx) is int)):
                raise ValueError("bad contract")
    result = {f: frozenset(info[f]) if f in info else None for f in functions if f not in bodies}
    direct = {f: local(functions[f], ir) for f, ir in bodies.items()}
    edges = {(f, g) for f, (_, calls) in direct.items() for g, _ in calls if g in bodies}
    group = components(sorted(bodies), sorted(edges))
    waiting = set(group.values())
    trace = []
    while waiting:
        ready = waiting - {group[f] for f, g in edges if group[f] != group[g] and group[g] in waiting}
        for label in sorted(ready):
            members = sorted(f for f in bodies if group[f] == label)
            result.update((f, frozenset()) for f in members)
            while True:
                new = {}
                for f in members:
                    effect, calls = direct[f]
                    for g, args in calls:
                        effect = merge(effect, rename(functions[f], args, result[g]))
                    new[f] = effect
                trace.append(new)
                if all(new[f] == result[f] for f in members):
                    break
                result.update(new)
        waiting -= ready
    return result, trace


def show(items):
    if items is None:
        return "?"
    return " ".join(sorted(f"{m}{p}[{k}]" for m, p, k in items)) or "-"


if __name__ == "__main__":
    fns, bodies = compile_files("../memory/gather.toy", "effects.toy")
    print("writers", *sorted(writers(bodies)))
    result, trace = solve(fns, bodies)
    for row in trace:
        if "ping" in row:
            print(" | ".join(f+" "+show(row[f]) for f in row))
    for name in sorted(result):
        print(name, show(result[name]))
    partial = {f: ir for f, ir in bodies.items() if f != "put"}
    for tag, contract in (("opaque", {}), ("declared", {"put": {("W", 0, 0)}})):
        answer, _ = solve(fns, partial, contract)
        print(tag, "relay", show(answer["relay"]), "gather", show(answer["gather"]))
