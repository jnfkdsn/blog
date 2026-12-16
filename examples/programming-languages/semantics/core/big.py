"""Big-step environment evaluator. Steps in the budget count rule visits, not reductions."""
from dataclasses import dataclass
from core.terms import FAIL, LOOP, function, names, scalar, subst


class Stuck(Exception):
    pass


class Failed(Exception):
    pass


class Limit(Exception):
    pass


@dataclass(frozen=True)
class Closure:
    code: tuple
    env: dict


def readback(v):
    if scalar(v):
        return v
    return subst(v.code, {x: readback(v.env[x]) for x in names(v.code) if x in v.env})


def evaluate(e, env=None, budget=160, *, dynamic=False):
    # The dynamic variant is a separate experiment with a different scoping rule.
    remaining = budget

    def ev(t, rho):
        nonlocal remaining
        if remaining <= 0:
            raise Limit()
        remaining -= 1
        if scalar(t):
            return t
        if t == FAIL:
            raise Failed()
        if t == LOOP:
            raise Limit()  # loop would consume every remaining visit
        if function(t):
            return Closure(t, {} if dynamic else rho)
        tag, *xs = t
        if tag == "var":
            if xs[0] not in rho:
                raise Stuck(t)
            return rho[xs[0]]
        if tag == "if":
            b = ev(xs[0], rho)
            if type(b) is not bool:
                raise Stuck(t)
            return ev(xs[1] if b else xs[2], rho)
        if tag == "zero":
            n = ev(xs[0], rho)
            if type(n) is not int:
                raise Stuck(t)
            return n == 0
        if tag == "+":
            a = ev(xs[0], rho)
            b = ev(xs[1], rho)
            if type(a) is not int or type(b) is not int:
                raise Stuck(t)
            return a + b
        if tag == "app":
            fn = ev(xs[0], rho)
            arg = ev(xs[1], rho)
            if not isinstance(fn, Closure):
                raise Stuck(t)
            local = dict(rho if dynamic else fn.env)
            if fn.code[0] == "rec":
                local[fn.code[1]] = fn
            local[fn.code[-2]] = arg
            return ev(fn.code[-1], local)
        raise ValueError(t)

    return ev(e, dict(env or {}))


def outcome(e, *, dynamic=False, **kwargs):
    """Lexical closures close over saved bindings. Dynamic functions remain open code."""
    try:
        result = evaluate(e, dynamic=dynamic, **kwargs)
        if dynamic and isinstance(result, Closure):
            return "value", result.code
        return "value", readback(result)
    except Stuck:
        return "stuck", None
    except Failed:
        return "error", None
    except Limit:
        return "limit", None
