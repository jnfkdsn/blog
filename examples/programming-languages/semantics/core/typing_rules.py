"""Ch. 5: annotated synthesis and checking. Also the monomorphic store rules of ch. 7.

Terms are well-formed trees from the constructors. Types are first-order trees.
Contexts map term names to closed monotypes, store typings map Loc to content types.
"""
from core.effects import Loc, UNIT

INT, BOOL, ONE = "Int", "Bool", "Unit"


def arrow(a, b):
    return ("->", a, b)


def product(a, b):
    return ("*", a, b)


def ref_type(a):
    return ("Ref", a)


def pretty(t):
    if not isinstance(t, tuple):
        return str(t)
    op, *parts = t
    if op == "Ref":
        return "Ref " + pretty(parts[0])
    return f"({pretty(parts[0])} {op} {pretty(parts[1])})"


def lam(name, domain, body):
    return ("lam", name, domain, body)


def ann(expr, t):
    return ("ann", expr, t)


def pair(a, b):
    return ("pair", a, b)


def fst(p):
    return ("fst", p)


def snd(p):
    return ("snd", p)


class TypingError(Exception):
    """A missing premise, distinguished from an object-language error."""


def require_type(t):
    if t in (INT, BOOL, ONE):
        return
    if isinstance(t, tuple) and t:
        arity = {"Ref": 1, "->": 2, "*": 2}.get(t[0])
        if arity == len(t) - 1:
            for child in t[1:]:
                require_type(child)
            return
    raise TypingError(f"invalid annotation {t!r}")


def expect(actual, wanted, where):
    if actual != wanted:
        raise TypingError(f"{where}: expected {pretty(wanted)}, got {pretty(actual)}")


def parts(t, kind, where):
    if not isinstance(t, tuple) or t[0] != kind:
        raise TypingError(f"{where}: expected {kind}, got {pretty(t)}")
    return t[1:]


def check(e, wanted, env=None, store=None, where="expression"):
    """Use an expected type at introductions, otherwise synthesize and compare."""
    require_type(wanted)
    if isinstance(e, tuple) and e[0] == "fun":
        _, x, body = e
        a, b = parts(wanted, "->", "lambda")
        check(body, b, {**(env or {}), x: a}, store, "lambda body")
    elif isinstance(e, tuple) and e[0] == "pair":
        a, b = parts(wanted, "*", "pair")
        check(e[1], a, env, store, "first component")
        check(e[2], b, env, store, "second component")
    else:
        expect(synth(e, env, store), wanted, where)


def synth(e, env=None, store=None):
    """Read the rules top to bottom. Never evaluate a branch to choose its type."""
    if env is None:
        env = {}
    if store is None:
        store = {}

    def infer(child):
        return synth(child, env, store)

    if type(e) is int:
        return INT
    if type(e) is bool:
        return BOOL
    if e == UNIT:
        return ONE
    if isinstance(e, Loc):
        if e not in store:
            raise TypingError(f"unknown location {e.number}")
        return ref_type(store[e])
    if not isinstance(e, tuple):
        raise TypingError(f"outside the fragment: {e}")
    tag, *xs = e
    if tag == "var":
        if xs[0] not in env:
            raise TypingError(f"unbound {xs[0]}")
        return env[xs[0]]
    if tag in ("+", "zero"):
        for n, operand in enumerate(xs, 1):
            expect(infer(operand), INT, f"{tag} operand {n}")
        return INT if tag == "+" else BOOL
    if tag == "if":
        test, yes, no = xs
        expect(infer(test), BOOL, "condition")
        result = infer(yes)
        expect(infer(no), result, "else branch")
        return result
    if tag == "lam":
        x, a, body = xs
        require_type(a)
        return arrow(a, synth(body, {**env, x: a}, store))
    if tag == "app":
        f, arg = xs
        a, b = parts(infer(f), "->", "application")
        check(arg, a, env, store, "argument")
        return b
    if tag == "pair":
        return product(infer(xs[0]), infer(xs[1]))
    if tag in ("fst", "snd"):
        left, right = parts(infer(xs[0]), "*", tag)
        return left if tag == "fst" else right
    if tag == "ann":
        check(xs[0], xs[1], env, store, "annotation")
        return xs[1]
    if tag == "fun":
        raise TypingError("unannotated lambda needs an expected function type")
    if tag == "ref":
        return ref_type(infer(xs[0]))
    if tag in ("!", ":="):
        a, = parts(infer(xs[0]), "Ref", tag)
        if tag == "!":
            return a
        expect(infer(xs[1]), a, "assigned value")
        return ONE
    if tag == ";":
        infer(xs[0])
        return infer(xs[1])
    raise TypingError(f"outside the fragment: {tag}")
