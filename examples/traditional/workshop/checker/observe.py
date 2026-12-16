"""Reference observations, never a source-to-machine implementation."""
from collections import Counter
from checker.graph import BINARY, fields, kind, name, require
from checker.ir import writes


def validate_test(program, t):
    fields(t, ["args", "result", "calls"] + (["memory", "after"] if program.views else []), "test")
    memory = t.get("memory", [])
    require(isinstance(memory, list) and all(kind(x) == "i32" for x in memory), "invalid memory")
    if program.views:
        require(isinstance(t["after"], list) and len(memory) == len(t["after"])
                and all(kind(x) == "i32" for x in t["after"]), "invalid final memory")
    require(isinstance(t["calls"], list) and all(kind(x) == "i32" for x in t["calls"])
            and (kind(t["result"]) == "i32" or t["result"] in ("overflow", "bounds")), "bad outcome")
    require(isinstance(t["args"], list) and len(t["args"]) == len(program.params), "wrong arity")
    for x, ty in zip(t["args"], program.params.values()):
        if ty == "view":
            require(isinstance(x, list) and len(x) == 2 and all(kind(i) == "i32" and i >= 0 for i in x)
                    and sum(x) <= len(memory), f"view must be [offset,length] within memory: {x}")
        else:
            require(kind(x) == ty, f"expected {ty}, got {x!r}")


def execute(p, t, home=None):
    validate_test(p, t)
    memory = t.get("memory", []).copy()
    env = dict(zip(p.params, t["args"]))
    calls, path, work = [], [], Counter()

    def read(x):
        return env[x] if name(x) else x

    def finish(r):
        return ({"result": r, "calls": calls, **({"after": memory} if p.views else {})}, path, work)

    prev, b = None, p.entry
    for _ in range(10000):
        path.append(b)
        env.update({d: read(src[prev]) for _, d, src in p.phis.get(b, [])})
        for row in p.blocks[b]:
            op = row[0]
            work[op] += 1
            if home is not None:
                work["slot-read"] += sum(type(home[x]) is int for x in p.operands(row))
                work["slot-write"] += sum(type(home[x]) is int for x in writes(row))
            if op == "ret":
                return finish(read(row[1]))
            if op in ("jump", "br", "jl"):
                take = op == "jump" or (read(row[1]) if op == "br" else read(row[1]) < read(row[2]))
                prev, b = b, row[1] if op == "jump" else row[-2 if take else -1]
                break
            if op == "parallel":
                env.update({d: read(x) for d, x in row[1:]})
                continue
            if op == "store":
                memory[read(row[1])] = read(row[2])
                continue
            x = read(row[2])
            if op == "call":
                calls.append(x)
            elif op == "addr":
                base, length = x
                i = read(row[3])
                if not 0 <= i < length:
                    return finish("bounds")
                x = base + i
            elif op == "load":
                x = memory[x]
            elif op in BINARY:
                x = BINARY[op](x, read(row[3]))
                if not kind(x):
                    return finish("overflow")
            env[row[1]] = x
    raise ValueError(f"inconclusive after 10000 blocks: {path[-6:]}")


def expected(t):
    return {k: t[k] for k in ("result", "calls", "after") if k in t}


def replay(program, tests, trace=False, home=None):
    require(isinstance(tests, list) and tests, "expected nonempty tests")
    counts = Counter()
    for i, t in enumerate(tests, 1):
        result, path, work = execute(program, t, home)
        if trace:
            print(f"  #{i} {t['args']} {' -> '.join(path[:24])} {result}  {dict(work)}")
        require(result == expected(t), f"test {i}: expected {expected(t)}, got {result}, path {path[:15]}")
        counts.update(work)
    return counts
