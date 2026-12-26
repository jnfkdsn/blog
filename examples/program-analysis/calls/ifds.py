"""Finite distributive, union-based dataflow problems.

Node names are globally unique, each procedure has one entry and one normal
exit. A call has its own continuation. Ordinary flow, call, return and bypass
are relations over facts including ZERO. No exceptions. Branch feasibility is not analyzed.
"""
from collections import defaultdict, deque
from dataclasses import dataclass

ZERO = "Λ"


def relation(keep=(), send=(), generate=()):
    return frozenset([(ZERO, ZERO), *((d, d) for d in keep), *send,
                      *((ZERO, d) for d in generate)])


def image(edges, facts):
    return {b for a, b in edges if a in facts}


def index(edges, inverse=False):
    table = defaultdict(list)
    for a, b in sorted(edges):
        if inverse:
            a, b = b, a
        table[a].append(b)
    return table


@dataclass(frozen=True)
class Call:
    target: str
    resume: str
    enter: frozenset
    leave: frozenset
    bypass: frozenset


class Program:
    def __init__(self, facts, procs, main="main"):
        self.main = main
        ordinary = frozenset(facts)
        if any(not isinstance(d, str) or d == ZERO for d in ordinary):
            raise ValueError("ordinary facts must be strings distinct from Λ")
        self.facts = ordinary | {ZERO}
        self.start, self.stop, self.owner = {}, {}, {}
        self.calls, self.normal = {}, {}
        self.callers = defaultdict(list)
        if main not in procs:
            raise ValueError("no root")

        def check(edges):
            if (not isinstance(edges, frozenset) or (ZERO, ZERO) not in edges
                    or any(a not in self.facts or b not in self.facts or
                           (b == ZERO and a != ZERO) for a, b in edges)):
                raise ValueError("invalid fact relation")

        for f, (s, t, blocks) in procs.items():
            if s not in blocks or t not in blocks or blocks[t] != ():
                raise ValueError("missing entry or explicit exit")
            self.start[f], self.stop[f] = s, t
            for u, arcs in blocks.items():
                if u in self.owner:
                    raise ValueError("node names must be distinct")
                self.owner[u] = f
                if isinstance(arcs, Call):
                    if arcs.target not in procs or arcs.resume not in blocks:
                        raise ValueError("unknown call target or continuation")
                    for rel in (arcs.enter, arcs.leave, arcs.bypass):
                        check(rel)
                    self.calls[u] = arcs
                    self.callers[arcs.target].append(u)
                else:
                    self.normal[u] = tuple(arcs)
                    for v, rel in self.normal[u]:
                        if v not in blocks:
                            raise ValueError("nonlocal ordinary edge")
                        check(rel)
        self.returns = self.can_return()

    def can_return(self):
        """Finite normal path from each procedure's own entry (ignore facts).

        A continuation needs both a reachable call and a returning callee.
        Do not carry even the bypass facts across a call with no finite return.
        """
        reached = set()
        todo = deque(self.start.values())
        while todo:
            u = todo.popleft()
            if u in reached:
                continue
            reached.add(u)
            f = self.owner[u]
            if self.stop[f] == u:
                todo.extend(self.calls[c].resume for c in self.callers[f] if c in reached)
            elif u in self.calls:
                call = self.calls[u]
                if self.stop[call.target] in reached:
                    todo.append(call.resume)
            else:
                todo.extend(v for v, _ in self.normal[u])
        return {p for p, v in self.stop.items() if v in reached}


def tabulate(p, *, lifo=False, trace=None):
    """Path edges (entry fact, node, fact) and call-site summary edges.

    On exit form leave o End first, then join with enter, then with prefixes.
    Separating the three products avoids a dense four-fact cross product.
    """
    paths, work = set(), deque()
    end = defaultdict(set)       # (procedure, entry fact) -> exit facts
    back = defaultdict(set)      # (site, callee entry fact) -> caller result facts
    summary = defaultdict(set)   # (site, caller fact) -> caller result facts
    prefixes = defaultdict(set)  # (site, caller fact) -> caller entry facts

    normal = {u: [(v, index(rel)) for v, rel in arcs] for u, arcs in p.normal.items()}
    enter = {c: index(site.enter) for c, site in p.calls.items()}
    inverse = {c: index(site.enter, True) for c, site in p.calls.items()}
    leave = {c: index(site.leave) for c, site in p.calls.items()}
    bypass = {c: index(site.bypass) for c, site in p.calls.items()}

    def push(a, node, d):
        item = a, node, d
        if item not in paths:
            paths.add(item)
            work.append(item)

    def resume(c, a, d, z, reason):
        if trace is not None:
            trace.append((reason, c, a, d, z))
        push(a, p.calls[c].resume, z)

    push(ZERO, p.start[p.main], ZERO)
    while work:
        a, u, d = work.pop() if lifo else work.popleft()
        f = p.owner[u]
        if u == p.stop[f]:
            end[f, a].add(d)
            for c in p.callers[f]:
                for z in leave[c][d]:
                    if z in back[c, a]:
                        continue
                    back[c, a].add(z)
                    for b in inverse[c][a]:
                        if z in summary[c, b]:
                            continue
                        summary[c, b].add(z)
                        for root in prefixes[c, b]:
                            resume(c, root, b, z, "new summary")
        elif u in p.calls:
            site = p.calls[u]
            prefixes[u, d].add(a)
            for i in enter[u][d]:
                push(i, p.start[site.target], i)
            if site.target in p.returns:
                for z in bypass[u][d]:
                    push(a, site.resume, z)
                for z in summary[u, d]:
                    resume(u, a, d, z, "old summary")
        else:
            for v, table in normal[u]:
                for z in table[d]:
                    push(a, v, z)

    # Only entries seeded from main were explored. Drop the distinguished zero.
    result = {u: set() for u in p.owner}
    for _, u, d in paths:
        if d != ZERO:
            result[u].add(d)
    return result, paths, dict(end), {key: row for key, row in summary.items() if row}


def relay(*, source=False, base=True):
    """May depend on a marked input. clean is unmarked. b starts marked."""
    def site(arg, dst, resume, keep):
        return Call("relay", resume, relation(send=[(arg, "p")]),
                    relation(send=[("ret", dst)]), relation(keep=keep))
    choices = [("C", relation(keep=["p"]))]
    if base:
        choices.append(("exit", relation(send=[("p", "ret")])))
    if source:
        choices.append(("exit", relation(generate=["ret"])))
    return Program({"raw", "clean", "a", "b", "p", "ret"}, {
        "main": ("start", "done", {
            "start": (("A", relation(generate=["raw", "b"])),),
            "A": site("raw", "a", "B", ["raw", "clean", "b"]),
            "B": site("clean", "b", "done", ["raw", "clean", "a"]),
            "done": (),
        }),
        "relay": ("entry", "exit", {
            "entry": tuple(choices),
            "C": site("p", "ret", "exit", []),
            "exit": (),
        }),
    })


def chain():
    """Two uses of id. The second needs the result produced by the first."""
    def call(arg, dst, resume):
        return Call("id", resume, relation(send=[(arg, "p")]),
                    relation(send=[("ret", dst)]), relation())
    return Program({"raw", "u", "v", "p", "ret"}, {
        "main": ("start", "done", {
            "start": (("A", relation(generate=["raw"])),),
            "A": call("raw", "u", "B"),
            "B": call("u", "v", "done"),
            "done": (),
        }),
        "id": ("entry", "exit", {
            "entry": (("exit", relation(send=[("p", "ret")])),),
            "exit": (),
        }),
    })


def residues(x=0, y=1, *, base=True):
    """a = R(x); b = R(y). A fact p3 means parameter p may be 3.

    At the recursive site, rename a returned value rj to r((j+2) mod 8).
    At B keep the result of A in the caller. Inputs are literals, generated
    from ZERO on entry. The two output sets do not encode correlations.
    """
    for z in (x, y):
        if type(z) is not int or z not in range(8):
            raise ValueError("expected residues modulo eight")
    p, r, a, b = [[name+str(i) for i in range(8)] for name in "prab"]
    choices = [("C", relation(keep=p))]
    if base:
        choices.append(("exit", relation(send=zip(p, r))))
    return Program(p+r+a+b, {
        "main": ("A", "done", {
            "A": Call("R", "B", relation(generate=[p[x]]),
                      relation(send=zip(r, a)), relation()),
            "B": Call("R", "done", relation(generate=[p[y]]),
                      relation(send=zip(r, b)), relation(keep=a)),
            "done": (),
        }),
        "R": ("entry", "exit", {
            "entry": tuple(choices),
            "C": Call("R", "exit", relation(keep=p),
                      relation(send=[(r[i], r[(i+2) % 8]) for i in range(8)]), relation()),
            "exit": (),
        }),
    })


if __name__ == "__main__":
    for label, program in (("base", relay()), ("source", relay(source=True)),
                           ("no base", relay(base=False))):
        trace = []
        result, paths, end, summary = tabulate(program, trace=trace)
        print(label, "returns", sorted(program.returns), "path edges", len(paths))
        for u in ("A", "entry", "exit", "B", "done"):
            print(" ", u, sorted(result[u]), "reached", any(n == u for _, n, _ in paths))
        for (name, i), facts in sorted(end.items()):
            if name == "relay":
                print("  end", i, sorted(facts))
        if label == "base":
            for record in sorted(trace):
                print(" ", *record)

    for flag in (True, False):
        log = []
        r, pe, end, _ = tabulate(residues(base=flag), trace=log)
        print("R base", flag, "path edges", len(pe))
        print("  C for p0", [z for _, c, _, b, z in log if c == "C" and b == "p0"])
        for arg in ("p0", "p1"):
            print(" ", arg, sorted(end.get(("R", arg), ())))
        print("  done", sorted(r["done"]), "reached", any(u == "done" for _, u, _ in pe))

    print("chain")
    trace = []
    result, _, _, _ = tabulate(chain(), trace=trace)
    for record in trace:
        if record[3] != ZERO:
            print(" ", *record)
    print("  done", sorted(result["done"]))
