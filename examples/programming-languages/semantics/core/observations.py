"""Ch. 8. Closing contexts on ch. 4 terms, and a separate finite-choice language."""
from dataclasses import dataclass
from core.terms import FAIL, LOOP, add, app, choice, fun, let, names, var
from core.effects import checked, emit, get, put, ref, seq


def aliases(shared, *, write=True):
    """Model one element of each of two outputs, not a tensor implementation."""
    p, q = var("p"), var("q")
    second = p if shared else ref(get(p))
    body = seq(put(p, 99), get(q)) if write else get(q)
    return let("p", ref(0), let("q", second, body))


def move(condition, expr):
    """Move a branch into a fresh binding. Callers still have to justify speculation."""
    used = names(condition, free=False) | names(expr, free=False)
    temp = "t"
    while temp in used:
        temp += "'"
    return (choice(condition, expr, 5),
            let(temp, expr, choice(condition, var(temp), 5)))


def twice_called(*, alias):
    """The same piece of code runs in two different parameter environments."""
    p, q, f = var("p"), var("q"), var("f")
    first = emit(app(f, ref(0)))
    last = app(f, p if alias else ref(0))
    bodies = move(seq(put(q, 9), True), get(p))
    return tuple(let("p", ref(2), let("f", fun("q", body), seq(first, last)))
                 for body in bodies)


def movements():
    p = var("p")
    yield "total", move(False, add(20, 22))
    yield "output", move(False, emit(42))
    yield "overflow", move(False, checked(2**31 - 1, 1))
    yield "loop", move(False, LOOP)
    # The condition writes before returning true. Bind p outside both terms.
    changed = move(seq(put(p, 9), True), get(p))
    yield "read", tuple(let("p", ref(2), e) for e in changed)


# No state, higher-order values or recursion here. loop is the only divergence.
PICK = "pick"


@dataclass(frozen=True)
class Behavior:
    status: str
    value: int | None = None
    events: tuple = ()

    def __str__(self):
        prefix = f"{list(self.events)} " if self.events else ""
        return prefix + (str(self.value) if self.status == "return" else self.status)


def returned(n):
    return Behavior("return", n)


def followed_by(prefixes, continuation):
    """Left-to-right sequencing. A failed or divergent path never enters the suffix."""
    outcomes = set()
    for first in prefixes:
        if first.status != "return":
            outcomes.add(first)
            continue
        for tail in continuation(first.value):
            outcomes.add(Behavior(tail.status, tail.value, first.events + tail.events))
    return outcomes


def behaviors(e, env=None):
    """All maximal observations on the chapter 8 integer fragment, without a fuel bound."""
    if env is None:
        env = {}
    if type(e) is int:
        return {returned(e)}
    if e == PICK:
        return {returned(0), returned(1)}
    if e == LOOP:
        return {Behavior("diverge")}
    if e == FAIL:
        return {Behavior("fail")}
    tag, *args = e
    if tag == "var":
        return {returned(env[args[0]])}
    if tag == "either":
        return behaviors(args[0], env) | behaviors(args[1], env)
    if tag == "let":
        # This fragment uses the retained let node (core.inference.bind).
        x, rhs, body = args
        return followed_by(behaviors(rhs, env), lambda n: behaviors(body, {**env, x: n}))
    if tag == "+":
        left, right = args
        return followed_by(behaviors(left, env), lambda a:
                           followed_by(behaviors(right, env), lambda b: {returned(a + b)}))
    if tag == "emit":
        return followed_by(behaviors(args[0], env), lambda n: {Behavior("return", n, (n,))})
    if tag == ";":
        return followed_by(behaviors(args[0], env), lambda _: behaviors(args[1], env))
    raise ValueError(f"outside the integer choice fragment: {e}")


def compare(source, target):
    """Return target behaviors that the source does not allow on this closed input."""
    return behaviors(target) - behaviors(source)
