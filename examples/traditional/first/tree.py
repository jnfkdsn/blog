"""Resolve, type-check and run small, already parsed teaching-language trees.

Names are written as strings, integer constants as ints. A statement carries
a line number. Handwritten trees default to (c: bool, x: i32) -> i32.
"""


from dataclasses import dataclass, field
from typing import Optional


@dataclass(frozen=True)
class Located:
    """Wrap an old-style tree component without losing its source interval."""
    value: object
    line: int
    span: tuple

    def __repr__(self):
        return repr(self.value)


def unpack(x, line):
    if isinstance(x, Located):
        return x.value, x.line, x.span
    return x, line, None


class BindingError(ValueError):
    def __init__(self, line, span, message):
        super().__init__(f"line {line}: {message}")
        self.span = span
        self.message = message


@dataclass(frozen=True)
class Node:
    op: str
    args: tuple
    line: int
    ty: Optional[str] = None  # Expressions have types. Statements do not.
    span: Optional[tuple] = field(default=None, compare=False)

    def __repr__(self):
        # Show just operands and declaration IDs in the first experiment.
        return repr((self.op, *self.args))


def source(first):
    return [
        (2, "if", "c", [first, (4, "discard", ("outside", "x"))]),
        (6, "return", "x"),
    ]


@dataclass(frozen=True)
class Signature:
    params: tuple
    result: str


HOST = Signature(("i32",), "i32")


class BoundsError(Exception):
    """An out-of-range source subscript, distinct from a Python indexing bug."""


def bind(body, params=(("c", "bool"), ("x", "i32")), result_type="i32", signatures=None):
    # Declaration numbers are local to a function. The caller checks duplicate formals.
    types = [ty for _, ty in params]
    scopes = [{name: i for i, (name, _) in enumerate(params)}]
    if signatures is None:
        signatures = {"outside": HOST}

    def lookup(name, line, span):
        for scope in reversed(scopes):
            if name in scope:
                return scope[name]
        raise BindingError(line, span, f"unknown name {name}")

    def place(e, line, span):
        _, base, index = e
        operands = expr(base, "[i32]", line), expr(index, "i32", line)
        return Node("addr", operands, line, "place(i32)", span)

    def expr(e, expected, line):
        e, line, span = unpack(e, line)
        if type(e) is bool:
            actual, code = "bool", ("const", e)
        elif type(e) is int:
            if not -(2**31) <= e < 2**31:
                raise BindingError(line, span, "literal out of range")
            actual, code = "i32", ("const", e)
        elif isinstance(e, str):
            d = lookup(e, line, span)
            actual, code = types[d], ("read", d)
        elif e[0] == "element":
            actual, code = "i32", ("load", place(e, line, span))
        elif e[0] == "call":
            name, where, site = unpack(e[1], line)
            if name not in signatures:
                raise BindingError(where, site, f"unknown function {name}")
            sig = signatures[name]
            if len(e) - 2 != len(sig.params):
                raise BindingError(line, span, f"{name} expects {len(sig.params)} arguments")
            operands = tuple(expr(arg, ty, line) for arg, ty in zip(e[2:], sig.params))
            actual = sig.result
            code = ("outside", *operands) if name == "outside" else ("invoke", name, *operands)
        elif e[0] == "outside" and len(e) == 2:
            actual, code = "i32", ("outside", expr(e[1], "i32", line))
        elif e[0] in ("&&", "||") and len(e) == 3:
            actual = "bool"
            code = (e[0], expr(e[1], "bool", line), expr(e[2], "bool", line))
        elif e[0] in ("<", ">") and len(e) == 3:
            actual = "bool"
            code = (e[0], expr(e[1], "i32", line), expr(e[2], "i32", line))
        elif e[0] in ("+", "-", "*") and len(e) == 3:
            actual = "i32"
            code = (e[0], expr(e[1], actual, line), expr(e[2], actual, line))
        else:
            raise BindingError(line, span, f"unsupported expression {e!r}")
        if expected is not None and actual != expected:
            raise BindingError(line, span, f"{e!r} has type {actual}, expected {expected}")
        return Node(code[0], code[1:], line, actual, span)

    def nested(stmts, depth):
        scopes.append({})
        arm = block(stmts, depth)
        scopes.pop()
        return arm

    def block(stmts, depth=0):
        code = []
        for stmt in stmts:
            raw, _, span = unpack(stmt, None)
            line, op, *args = raw
            if op == "var":
                name, rhs = args[:2]
                ty = args[2] if len(args) > 2 else "i32"
                name, where, name_span = unpack(name, line)
                if name in scopes[-1]:
                    raise BindingError(where, name_span, f"repeated name {name}")
                init = expr(rhs, ty, line)  # still in the old environment
                d = len(types)
                types.append(ty)
                scopes[-1][name] = d
                code.append(Node("write", (d, init), line, span=span))
            elif op == "assign":
                name, where, site = unpack(args[0], line)
                d = lookup(name, where, site)
                if types[d] == "[i32]":
                    raise BindingError(where, site, "assign an element, not a view")
                code.append(Node("write", (d, expr(args[1], types[d], line)), line, span=span))
            elif op == "store":
                target = place(*unpack(args[0], line))
                rhs = expr(args[1], "i32", line)
                code.append(Node("store", (target, rhs), line, span=span))
            elif op in ("if", "while"):
                condition = expr(args[0], "bool", line)
                arm = nested(args[1], depth + int(op == "while"))
                parts = (condition, arm)
                if op == "if" and len(args) == 3:
                    parts += (nested(args[2], depth),)
                code.append(Node(op, parts, line, span=span))
            elif op in ("break", "continue"):
                if not depth:
                    raise BindingError(line, span, f"{op} outside loop")
                code.append(Node(op, (), line, span=span))
            elif op in ("discard", "return"):
                expected = result_type if op == "return" else None
                code.append(Node(op, (expr(args[0], expected, line),), line, span=span))
            else:
                raise ValueError(op)
        return code

    return block(body)


def falls_through(code):
    """Could the end of this sequence be reached by normal execution?"""
    for stmt in code:
        if stmt.op in ("return", "break", "continue"):
            return False
        if stmt.op == "if" and len(stmt.args) == 3:
            if not any(falls_through(arm) for arm in stmt.args[1:]):
                return False
        # Even a while with a returning body may execute zero iterations.
    return True


def run(code, *args, functions=None):
    events = []
    try:
        return _call(code, args, functions, events), events
    except OverflowError:
        return "overflow", events
    except BoundsError:
        return "bounds", events


def _call(code, actuals, functions, events):
    values = dict(enumerate(actuals))

    def locate(e):
        view = value(e.args[0])
        i = value(e.args[1])
        if not 0 <= i < view.length:
            raise BoundsError
        return view.cells, view.start + i

    def value(e):
        op, args = e.op, e.args
        if op == "const":
            return args[0]
        if op == "read":
            return values[args[0]]
        if op == "load":
            cells, pos = locate(args[0])
            return cells[pos]
        if op == "invoke":
            inputs = [value(arg) for arg in args[1:]]
            return _call(functions[args[0]], inputs, functions, events)
        if op == "outside":
            v = value(args[0])
            events.append(v)
            return v
        if op == "&&":
            return value(args[0]) and value(args[1])
        if op == "||":
            return value(args[0]) or value(args[1])
        if op == "<":
            return value(args[0]) < value(args[1])
        if op == ">":
            return value(args[0]) > value(args[1])
        if op in ("+", "-", "*"):
            left, right = value(args[0]), value(args[1])
            if op == "+":
                v = left + right
            elif op == "-":
                v = left - right
            else:
                v = left * right
            if not -(2**31) <= v < 2**31:
                raise OverflowError
            return v
        raise ValueError(op)

    def execute(stmts):
        # Return an abrupt completion to the enclosing block, or None.
        for stmt in stmts:
            op, args = stmt.op, stmt.args
            if op == "write":
                values[args[0]] = value(args[1])
            elif op == "store":
                cells, pos = locate(args[0])
                cells[pos] = value(args[1])
            elif op == "discard":
                value(args[0])
            elif op == "return":
                return value(args[0])
            elif op in ("break", "continue"):
                return op
            elif op == "if":
                other = args[2] if len(args) == 3 else []
                result = execute(args[1] if value(args[0]) else other)
                if result is not None:
                    return result
            elif op == "while":
                while value(args[0]):
                    result = execute(args[1])
                    if result == "break":
                        break
                    if result is not None and result != "continue":
                        return result
            else:
                raise ValueError(op)
        return None

    result = execute(code)
    if result is None:
        raise ValueError("missing return")
    return result


if __name__ == "__main__":
    for op, expected in [("var", 10), ("assign", 7)]:
        code = bind(source((3, op, "x", 7)))
        print(op, code)
        for c in (True, False):
            result = run(code, c, 10)
            print(" ", c, result)
            assert result == ((expected, [7]) if c else (10, []))
    init = bind(source((3, "var", "x", ("+", "x", 1))))
    assert run(init, True, 10) == (10, [11])
    for wrong in [source((3, "var", "x", "c")),
                  source((3, "assign", "y", 7)),
                  [(2, "if", "x", []), (3, "return", "x")]]:
        try:
            bind(wrong)
        except ValueError as error:
            print(error)
        else:
            raise AssertionError("invalid program accepted")

    partial = bind([(2, "if", "c", [(2, "return", 7)])])
    assert run(partial, True, 10) == (7, [])
    try:
        run(partial, False, 10)
    except ValueError as error:
        assert str(error) == "missing return"
        print(error)
    else:
        raise AssertionError("expected failure along the false branch")

    left, right = ("outside", 3), ("+", "x", 1)
    for a, b, expected in [(left, right, [3]), (right, left, [])]:
        code = bind([(2, "return", ("+", a, b))])
        observed = run(code, True, 2**31 - 1)
        print(observed)
        assert observed == ("overflow", expected)
