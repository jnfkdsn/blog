"""Execute the ordinary CFGs of Chapters 6–8 and optional SSA phi tables. Python 3.9+."""

CHOOSE = {
    "A": [("br", "c", "T", "F")],
    "T": [("inc", "x"), ("jump", "J")],
    "F": [("jump", "J")],
    "J": [("ret", "x")],
}
EARLY = {
    "A": [("br", "c", "T", "F")],
    "T": [("ret", "x")],
    "F": [("jump", "J")],
    "J": [("call", "v", "x"), ("ret", "v")],
}
BOTH = {
    "A": EARLY["A"],
    "T": EARLY["T"],
    "F": EARLY["J"],
}
GUARDED = {
    "A": [("br", "c", "R", "F")],
    "R": [("call", "v", "x"), ("lt", "ok", 0, "v"), ("br", "ok", "T", "F")],
    "T": [("ret", 1)],
    "F": [("ret", 0)],
}
# Fault injection: compute the right operand unconditionally.
EAGER = {
    **GUARDED,
    "A": [("call", "v", "x"), ("br", "c", "R", "F")],
    "R": GUARDED["R"][1:],
}
REPEAT = {
    "A": [("set", "i", 0), ("jump", "H")],
    "H": [("lt", "more", "i", "n"), ("br", "more", "B", "X")],
    "B": [("inc", "x"), ("inc", "i"), ("jump", "H")],
    "X": [("ret", "x")],
}


def run(graph, *, functions=None, phis=None, function_phis=None, **values):
    events, path = [], []
    block = "A"

    def read(arg):
        return values[arg] if isinstance(arg, str) else arg

    while True:
        if phis and phis[block]:
            pred = path[-1]
            # All right-hand sides see the same state, including on a backedge.
            chosen = {dst: read(args[pred]) for dst, args in phis[block].items()}
            values.update(chosen)
        path.append(block)
        for op, *args in graph[block]:
            if op == "ret":
                return read(args[0]), events, path
            if op == "jump":
                block = args[0]
                break
            if op == "br":
                test, yes, no = args
                block = yes if read(test) else no
                break
            dest = args[0]
            if op == "set":
                values[dest] = read(args[1])
            elif op == "addr":
                view, i = read(args[1]), read(args[2])
                if i < 0 or i >= view.length:
                    return "bounds", events, path
                values[dest] = (view.cells, view.start + i)
            elif op == "load":
                cells, pos = read(args[1])
                values[dest] = cells[pos]
            elif op == "store":
                cells, pos = read(args[0])
                cells[pos] = read(args[1])
            elif op == "call":
                v = read(args[1])
                events.append(v)
                values[dest] = v
            elif op == "invoke":
                actuals = {f"v{i}": read(a) for i, a in enumerate(args[2:])}
                callee = args[1]
                result, calls, _ = run(functions[callee], functions=functions,
                                       phis=(function_phis or {}).get(callee),
                                       function_phis=function_phis, **actuals)
                events.extend(calls)
                if result in ("overflow", "bounds"):
                    return result, events, path
                values[dest] = result
            elif op == "lt":
                values[dest] = read(args[1]) < read(args[2])
            elif op in ("inc", "add", "sub", "mul"):
                a, b = (dest, 1) if op == "inc" else args[1:]
                left, right = read(a), read(b)
                if op == "sub":
                    total = left - right
                elif op == "mul":
                    total = left * right
                else:
                    total = left + right
                if not -(2**31) <= total < 2**31:
                    return "overflow", events, path
                values[dest] = total
            else:
                raise ValueError(op)
        else:
            raise ValueError(f"block {block} has no terminator")


if __name__ == "__main__":
    for name, graph in [("choose", CHOOSE), ("early", EARLY), ("both", BOTH),
                        ("guarded", GUARDED), ("eager", EAGER)]:
        for c in (True, False):
            v, events, path = run(graph, c=c, x=10)
            print(name, c, "->".join(path), v, events)
    for n in range(3):
        v, events, path = run(REPEAT, n=n, x=10)
        print("repeat", n, "->".join(path), v, events)

    for x in (-3, 0, 10, 41):
        for c in (True, False):
            assert run(CHOOSE, c=c, x=x)[:2] == (x + int(c), [])
            for graph in (EARLY, BOTH):
                assert run(graph, c=c, x=x)[:2] == (x, [] if c else [x])
            assert run(GUARDED, c=c, x=x)[:2] == (int(c and x > 0), [x] if c else [])
            assert run(EAGER, c=c, x=x)[:2] == (int(c and x > 0), [x])
        for n in range(6):
            assert run(REPEAT, n=n, x=x)[:2] == (x + n, [])
    assert run(CHOOSE, c=False, x=2**31 - 1)[0] == 2**31 - 1
    assert run(CHOOSE, c=True, x=2**31 - 1)[0] == "overflow"
