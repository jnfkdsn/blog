"""Execute the ordinary CFGs of Chapters 6–8 and optional SSA phi tables. Python 3.9+."""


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
