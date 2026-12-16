"""Chapters 3–4. Big steps with a fresh store per evaluation. Python 3.10+."""
from dataclasses import dataclass, field
from core.terms import FAIL, LOOP, function, scalar
from core.big import Closure, Failed, Limit, Stuck


def ref(e):
    return ("ref", e)


def get(e):
    return ("!", e)


def put(target, rhs):
    return (":=", target, rhs)


def seq(first, rest):
    return (";", first, rest)


def emit(e):
    return ("emit", e)


def checked(a, b):
    return ("+32", a, b)


def raise_(e):
    return ("raise", e)


def handle(body, name, handler):
    return ("try", body, name, handler)


@dataclass(frozen=True)
class Loc:
    number: int


@dataclass(frozen=True)
class Unit:
    pass


UNIT = Unit()


class Raised(Exception):
    """Only this signal belongs to the language's try expression."""


@dataclass
class Run:
    status: str = "value"
    value: object = None
    store: dict = field(default_factory=dict)
    events: list = field(default_factory=list)
    trace: list = field(default_factory=list)


def evaluate(e, *, start=0, budget=180):
    """Thread the one current store through a left-to-right recursive traversal."""
    run = Run()
    remaining = budget

    def ev(t, rho):
        nonlocal remaining
        if remaining <= 0:
            raise Limit()
        remaining -= 1
        if scalar(t) or t == UNIT:
            return t
        if t == FAIL:
            raise Failed()
        if t == LOOP:
            raise Limit()
        if function(t):
            return Closure(t, rho)
        tag, *parts = t
        if tag == "var":
            if parts[0] not in rho:
                raise Stuck()
            return rho[parts[0]]
        if tag == "try":
            body, x, handler = parts
            try:
                return ev(body, rho)
            except Raised as signal:
                return ev(handler, {**rho, x: signal.args[0]})
        a = ev(parts[0], rho)
        if tag == "if":
            if type(a) is not bool:
                raise Stuck()
            return ev(parts[1] if a else parts[2], rho)
        if tag == ";":
            return ev(parts[1], rho)
        if tag == "ref":
            cell = Loc(start + len(run.store))
            run.store[cell] = a
            return cell
        if tag == "!":
            if not isinstance(a, Loc) or a not in run.store:
                raise Stuck()
            return run.store[a]
        if tag in ("zero", "raise", "emit"):
            if type(a) is not int:
                raise Stuck()
            if tag == "zero":
                return a == 0
            if tag == "raise":
                raise Raised(a)
            run.events.append(a)
            return a
        b = ev(parts[1], rho)
        if tag == ":=":
            if not isinstance(a, Loc) or a not in run.store:
                raise Stuck()
            run.store[a] = b
            return UNIT
        if tag == "app":
            if not isinstance(a, Closure):
                raise Stuck()
            env = a.env.copy()
            if a.code[0] == "rec":
                env[a.code[1]] = a
            env[a.code[-2]] = b
            return ev(a.code[-1], env)
        if tag in ("+", "+32"):
            if type(a) is not int or type(b) is not int:
                raise Stuck()
            if tag == "+32":
                lo, hi = -(2**31), 2**31
                if not (lo <= a < hi and lo <= b < hi):
                    raise Stuck()
                if not lo <= a+b < hi:
                    raise Failed()
            return a+b
        raise ValueError(tag)

    try:
        run.value = ev(e, {})
    except Raised as signal:
        run.status, run.value = "raised", signal.args[0]
    except Failed:
        run.status = "error"
    except Stuck:
        run.status = "stuck"
    except Limit:
        run.status = "limit"
    return run
