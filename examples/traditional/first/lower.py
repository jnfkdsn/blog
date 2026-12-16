"""Build ordinary CFGs from checked trees. No parser or SSA construction required."""
import json
import sys

import paths
import tree

TERMINATORS = {"jump": 1, "br": 3, "ret": 1}


def check(graph):
    """Check block boundaries and destinations, not semantic equivalence."""
    if "A" not in graph:
        raise ValueError("missing entry")
    for name, block in graph.items():
        if not block or block[-1][0] not in TERMINATORS:
            raise ValueError(f"{name}: missing terminator")
        if any(inst[0] in TERMINATORS for inst in block[:-1]):
            raise ValueError(f"{name}: instruction after terminator")
        op, *args = block[-1]
        if len(args) != TERMINATORS[op]:
            raise ValueError(f"{name}: malformed {op}")
        targets = args[1:] if op == "br" else args if op == "jump" else []
        for target in targets:
            if target not in graph:
                raise ValueError(f"{name}: missing target {target}")


def lower(code, trace=None):
    graph = {}
    temps = 0

    def record():
        if trace is not None:
            trace.append({k: list(v) for k, v in graph.items()})

    def new():
        label = "A" if not graph else f"B{len(graph)}"
        graph[label] = []
        record()
        return label

    def emit(b, *inst):
        block = graph[b]
        if block and block[-1][0] in TERMINATORS:
            raise ValueError(f"{b}: already closed")
        block.append(inst)
        record()

    def temp():
        nonlocal temps
        result = f"t{temps}"
        temps += 1
        return result

    def address(e, b):
        b, view = calc(e.args[0], b)
        b, index = calc(e.args[1], b)
        p = temp()
        emit(b, "addr", p, view, index)
        return b, p

    def calc(e, b):
        """Produce an operand along with the block where it becomes usable."""
        op, args = e.op, e.args
        if op == "const":
            return b, args[0]
        if op == "read":
            return b, f"v{args[0]}"
        if op == "load":
            b, p = address(args[0], b)
            t = temp()
            emit(b, "load", t, p)
            return b, t
        if op in ("&&", "||"):
            yes, no, done = new(), new(), new()
            branch(e, b, yes, no)
            t = temp()
            for arm, flag in [(yes, True), (no, False)]:
                emit(arm, "set", t, flag)
                emit(arm, "jump", done)
            return done, t
        if op == "invoke":
            actuals = []
            for arg in args[1:]:
                b, operand = calc(arg, b)
                actuals.append(operand)
            t = temp()
            emit(b, "invoke", t, args[0], *actuals)
            return b, t
        b, left = calc(args[0], b)
        if op == "outside":
            t = temp()
            emit(b, "call", t, left)
            return b, t
        b, right = calc(args[1], b)
        t = temp()
        if op in ("+", "-", "*"):
            emit(b, {"+": "add", "-": "sub", "*": "mul"}[op], t, left, right)
        elif op == "<":
            emit(b, "lt", t, left, right)
        elif op == ">":
            emit(b, "lt", t, right, left)
        else:
            raise ValueError(op)
        return b, t

    def branch(e, b, yes, no):
        """Close b so that the condition transfers control to yes or no."""
        if e.op in ("&&", "||"):
            left, right = e.args
            rhs = new()
            if e.op == "&&":
                branch(left, b, rhs, no)
            else:
                branch(left, b, yes, rhs)
            branch(right, rhs, yes, no)
        else:
            b, test = calc(e, b)
            emit(b, "br", test, yes, no)

    def sequence(stmts, b, loop=None):
        """Return one open block, or None if no path falls through."""
        for stmt in stmts:
            if b is None:
                break
            op, args = stmt.op, stmt.args
            if op == "write":
                b, v = calc(args[1], b)
                emit(b, "set", f"v{args[0]}", v)
            elif op == "store":
                b, p = address(args[0], b)
                b, v = calc(args[1], b)
                emit(b, "store", p, v)
            elif op == "discard":
                b, _ = calc(args[0], b)
            elif op == "return":
                b, v = calc(args[0], b)
                emit(b, "ret", v)
                b = None
            elif op == "if":
                yes, no = new(), new()
                branch(args[0], b, yes, no)
                p = sequence(args[1], yes, loop)
                q = sequence(args[2] if len(args) == 3 else [], no, loop)
                if p is None or q is None:
                    b = q if p is None else p
                else:
                    b = new()
                    emit(p, "jump", b)
                    emit(q, "jump", b)
            elif op == "while":
                head, body, exit_ = new(), new(), new()
                emit(b, "jump", head)
                branch(args[0], head, body, exit_)
                end = sequence(args[1], body, (head, exit_))
                if end is not None:
                    emit(end, "jump", head)
                b = exit_
            elif op in ("break", "continue"):
                head, exit_ = loop
                emit(b, "jump", exit_ if op == "break" else head)
                b = None
            else:
                raise ValueError(f"line {stmt.line}: unsupported {op}")
        return b

    end = sequence(code, new())
    if end is not None:
        raise ValueError(f"missing return at {end}")
    check(graph)
    return graph


CHOOSE = [(2, "if", "c", [(3, "assign", "x", ("+", "x", 1))]),
          (5, "return", "x")]
GUARD = ("&&", "c", (">", ("outside", "x"), 0))
GUARDED = [(2, "if", GUARD, [(3, "return", 1)]), (5, "return", 0)]
# Step over 2, stop before 4. Nothing after continue/break executes this round.
SCAN = [
    (2, "var", "i", 0),
    (3, "while", ("<", "i", "x"), [
        (4, "assign", "i", ("+", "i", 1)),
        (5, "if", ("<", "i", 3), [
            (6, "if", (">", "i", 1), [(6, "continue")])]),
        (8, "if", (">", "i", 3), [(8, "break")]),
        (9, "discard", ("outside", "i"))]),
    (11, "return", "i")]


def show():
    for name, source in [("choose", CHOOSE), ("guarded", GUARDED), ("scan", SCAN)]:
        print(name)
        code = tree.bind(source)
        graph = lower(code)
        for label, insts in graph.items():
            print(label + ":")
            for inst in insts:
                print("  ", *inst)
        for c, x in [(False, 10), (True, 0), (True, 10), (True, 2**31 - 1)]:
            v, log, path = paths.run(graph, v0=c, v1=x)
            assert (v, log) == tree.run(code, c, x)
            print(c, x, "->".join(path), v, log)
    try:
        lower(tree.bind([(2, "if", "c", [(2, "return", 7)])]))
    except ValueError as error:
        print(error)
    else:
        raise AssertionError("partial return accepted")


if __name__ == "__main__":
    if sys.argv[1:] == ["--frames"]:
        trace = []
        lower(tree.bind(CHOOSE), trace)
        print(json.dumps(trace, indent=2))
    else:
        show()
