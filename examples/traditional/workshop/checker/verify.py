"""Small-graph checks by path witnesses, independent of a student's solver."""
from checker.graph import END, fields, inputs, name, require, walk


def compare_set(label, actual, expected, sites=False):
    require(isinstance(actual, list), f"{label}: expected a list")
    if sites:
        for d in actual:
            require(isinstance(d, list) and len(d) == 3 and name(d[0]) and name(d[1])
                    and type(d[2]) is int, f"{label}: expected [variable,block,index], got {d!r}")
        actual = [tuple(d) for d in actual]
    else:
        require(all(name(x) for x in actual), f"{label}: expected names")
    got = set(actual)
    require(len(got) == len(actual), f"{label}: repeated element")
    if got != expected:
        raise ValueError(f"{label}: missing {sorted(expected - got)}, extra {sorted(got - expected)}")


def flow(g, reply, part=None):
    """Check entry facts by cutting paths at redefinitions or a proposed dominator."""
    fields(reply, g.code, "flow: reachable blocks")
    keys = {"reach", "live", "idom", "frontier"}
    needed = {None: keys, "reach": {"reach"}, "live": {"live"},
              "dom": {"idom", "frontier"}}[part]
    # Removing d breaks every path to a strict descendant.
    if "idom" in needed:
        below = {d: g.code.keys() - walk(g.succ, g.entry, {d}) for d in g.code}

    stops = {}
    for d, writes in g.last.items():
        for v in writes:
            stops.setdefault(v, set()).add(d)
    for b, facts in reply.items():
        require(isinstance(facts, dict) and needed <= facts.keys() <= keys,
                f"{b}: expected fields {sorted(needed)}")
        if "reach" in needed:
            sites = {(v, g.entry, 0) for v in g.params} if b == g.entry else set()
            for p in g.pred[b]:
                for v in stops.keys() | g.params.keys():
                    writes = stops.get(v, set())
                    sources = walk(g.pred, p, writes)
                    for d in sources & writes:
                        sites.add((v, d, g.last[d][v]))
                    if v in g.params and g.entry in sources - writes:
                        sites.add((v, g.entry, 0))
            compare_set(f"{b}.reach", facts["reach"], sites, sites=True)
        if "live" in needed:
            live = set()
            for d, names in g.early.items():
                for v in names:
                    if d in walk(g.succ, b, stops.get(v, set())):
                        live.add(v)
            compare_set(f"{b}.live", facts["live"], live)
        if "idom" in needed:
            strict = {d for d in below if b in below[d]}
            closest = next((d for d in strict if not below[d] & strict), None)
            require(facts["idom"] == closest, f"{b}.idom: expected {closest}, got {facts['idom']!r}")
            boundary = {s for p in below[b] | {b} for s in g.succ[p] if s not in below[b]}
            compare_set(f"{b}.frontier", facts["frontier"], boundary)


def ssa(g, reply):
    """Check a renaming certificate. No prescribed names, order or phi placement."""
    fields(reply, ("blocks", "phis"), "ssa")
    code, phis = reply["blocks"], reply["phis"]
    fields(code, g.code, "SSA: reachable blocks")
    require(isinstance(phis, dict) and phis.keys() <= g.code.keys(),
            "phis: expected a map keyed by reachable blocks")
    defined = set(g.params)
    originals = defined.union(*(d.keys() for d in g.last.values()))
    at_entry = {b: {} for b in code}
    at_exit = {}
    pending = []

    def define(out, where):
        require(name(out) and out not in defined, f"{where}: invalid or duplicate SSA definition {out!r}")
        defined.add(out)

    for b, rows in phis.items():
        require(isinstance(rows, list), f"{b}.phis: expected a list")
        for row in rows:
            require(b != g.entry and isinstance(row, list) and len(row) == 3,
                    f"{b}: phi outside entry should be [variable,result,inputs]")
            v, out, edges = row
            require(name(v) and v in originals and v not in at_entry[b],
                    f"{b}: unknown or repeated phi variable {v!r}")
            define(out, b)
            fields(edges, g.pred[b], f"{b}: phi {out} predecessors")
            at_entry[b][v] = out
            for p, arg in edges.items():
                pending.append((p, v, arg, f"{p} -> {b}: phi {out}"))

    def match(where, v, use, expected):
        require(use == expected, f"{where}: {v} must read {expected!r}, got {use!r}")

    for b, original in g.code.items():
        require(isinstance(code[b], list) and len(code[b]) == len(original),
                f"{b}: keep every original instruction during renaming")
        current = {v: v for v in g.params} if b == g.entry else dict(at_entry[b])
        for i, (before, after) in enumerate(zip(original, code[b]), 1):
            op = before[0]
            where = f"{b}:{i}"
            require(isinstance(after, list) and len(after) == len(before) and after[0] == op,
                    f"{where}: keep opcode and arity of {before}")
            if op in ("br", "jump"):
                first_target = 2 if op == "br" else 1
                require(after[first_target:] == before[first_target:],
                        f"{where}: changed control flow")
            for v, use in zip(inputs(before), inputs(after)):
                if not name(v):
                    require(type(v) is type(use) and v == use, f"{where}: changed literal {v!r}")
                elif v in current:
                    match(where, v, use, current[v])
                else:
                    for p in g.pred[b]:
                        pending.append((p, v, use, f"{where} via {p}"))
            if op not in END:
                define(after[1], where)
                current[before[1]] = after[1]
        at_exit[b] = current

    # On every incoming path, the nearest write (including an entry phi) must
    # give this exact operand. A dominating but stale version fails this check.
    for start, v, use, where in pending:
        require(name(use) and use in defined, f"{where}: undefined SSA name {use!r}")
        stops = {b for b in code if v in at_exit[b]}
        sources = walk(g.pred, start, stops)
        require(g.entry not in sources or g.entry in stops,
                f"{where}: no value for {v} on some path")
        for d in sorted(sources & stops):
            match(f"{where} (last definition in {d})", v, use, at_exit[d][v])
