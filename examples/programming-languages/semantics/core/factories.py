"""Closed, annotated terms for ch. 9. The only evaluator here is the ch. 7 machine."""
from core.effects import UNIT, get, put, ref, seq
from core.terms import add, app, choice, var, zero
from core.typed_steps import observe
from core.typing_rules import INT, arrow, lam, pair, ref_type

HANDLE = arrow(INT, INT)
FACTORY = arrow(INT, HANDLE)
CELL = ref_type(INT)
VARIANTS = ("single", "split", "shared")


def local(x, domain, rhs, body):
    """A monomorphic let. Binding still follows the call-by-value rule."""
    return app(lam(x, domain, body), rhs)


def make(variant):
    """A factory is evaluated once. Its private allocations can occur at different times."""
    if variant == "single":
        n = var("n")
        tick = lam("z", INT, seq(put(n, add(get(n), 1)), get(n)))
        return lam("u", INT, local("n", CELL, ref(0), tick))

    b, d = var("b"), var("d")
    increment = put(d, add(get(d), 1))
    merge = seq(put(b, add(get(b), get(d))), put(d, 0))
    flush = choice(zero(add(get(d), -4)), merge, UNIT)
    tick = lam("z", INT, seq(increment, seq(flush, add(get(b), get(d)))))
    if variant == "split":
        body = local("b", CELL, ref(0), local("d", CELL, ref(0), tick))
        return lam("u", INT, body)
    if variant == "shared":
        # Keep a private base, but (incorrectly) hoist the delta outside λu.
        return local("d", CELL, ref(0), lam("u", INT, local("b", CELL, ref(0), tick)))
    raise ValueError(variant)


def program(variant, calls, alias=False):
    """Return all replies as a right-nested product, ending in unit."""
    body = UNIT
    for name in reversed(calls):
        if name not in ("f", "g"):
            raise ValueError(name)
        body = pair(app(var(name), 0), body)
    new = app(var("make"), 0)
    body = local("g", HANDLE, var("f") if alias else new, body)
    body = local("f", HANDLE, new, body)
    return local("make", FACTORY, make(variant), body)


def run(variant, calls, alias=False):
    """The result is public. The final cells (in allocation order) are for the diagram."""
    expr = program(variant, calls, alias)
    for _, result, heap, _ in observe(expr, limit=20 + 24 * len(calls)):
        pass
    replies = []
    while result != UNIT:
        tag, value, result = result
        assert tag == "pair" and type(value) is int
        replies.append(value)
    return replies, list(heap.values())


def snapshots(calls, alias=False):
    """Re-run each short prefix from the same closed definitions, never mutating a past run."""
    return [{name: run(name, calls[:i], alias) for name in VARIANTS}
            for i in range(len(calls) + 1)]
