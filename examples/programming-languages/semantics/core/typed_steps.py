"""Ch. 7. Small steps on closed terms with annotated lambdas, products and references.

step has no type argument. The separate observer reconstructs an extension
after allocation and checks both the residual term and every stored value.
"""
from core.big import Stuck
from core.effects import Loc, UNIT
from core.typing_rules import TypingError, synth, expect, pretty


def value(e):
    if type(e) in (int, bool) or e == UNIT or isinstance(e, Loc):
        return True
    return isinstance(e, tuple) and (e[0] == "lam" or
                                     (e[0] == "pair" and value(e[1]) and value(e[2])))


def replace_closed(e, name, v):
    """Here v has no free term variables. Respect shadowing; never descend into types."""
    if not isinstance(e, tuple):
        return e
    tag, *parts = e
    if tag == "var":
        return v if parts[0] == name else e
    if tag == "lam":
        x, t, body = parts
        return e if x == name else (tag, x, t, replace_closed(body, name, v))
    return (tag, *(replace_closed(child, name, v) for child in parts))


def step(e, heap):
    """Reduce a non-value. A final value is not a stuck expression."""
    if value(e):
        raise ValueError("already a value, no step needed")
    if not isinstance(e, tuple):
        raise Stuck()
    tag, *args = e
    if tag not in ("if", "zero", "+", "pair", "fst", "snd", "app", "ref", "!", ":=", ";"):
        raise Stuck()
    strict = 1 if tag in ("if", ";") else len(args)
    for i in range(strict):
        if not value(args[i]):
            rule, args[i], after = step(args[i], heap)
            return rule, (tag, *args), after
    a = args[0]
    if tag == "if" and type(a) is bool:
        return "if", args[1] if a else args[2], heap
    if tag == "zero" and type(a) is int:
        return "zero", a == 0, heap
    if tag == "+" and all(type(v) is int for v in args):
        return "+", a + args[1], heap
    if tag == "app" and isinstance(a, tuple) and a[0] == "lam":
        return "β", replace_closed(a[3], a[1], args[1]), heap
    if tag in ("fst", "snd") and isinstance(a, tuple) and a[0] == "pair":
        return tag, a[1 if tag == "fst" else 2], heap
    if tag == ";":
        return "seq", args[1], heap
    if tag == "ref":
        loc = Loc(1 + max((p.number for p in heap), default=-1))
        return "alloc", loc, {**heap, loc: a}
    if tag == "!" and isinstance(a, Loc) and a in heap:
        return "read", heap[a], heap
    if tag == ":=" and isinstance(a, Loc) and a in heap:
        return "write", UNIT, {**heap, a: args[1]}
    raise Stuck()


def compatible(heap, sigma):
    if heap.keys() != sigma.keys():
        raise TypingError("store domain differs from store typing")
    for loc, v in heap.items():
        if not value(v):
            raise TypingError("store contains a non-value")
        expect(synth(v, store=sigma), sigma[loc], f"location {loc.number}")


def require_annotated(e):
    # Even a lambda body that will never run must belong to the stated fragment.
    if not isinstance(e, tuple):
        return
    tag = e[0]
    if tag in ("fun", "ann"):
        raise TypingError("stepper requires typed lambdas, without expression ascriptions")
    for child in e[3:] if tag == "lam" else e[1:]:
        require_annotated(child)


def observe(e, limit=100):
    """Yield initial and post-step states. Only the annotated fragment is executable here."""
    require_annotated(e)
    heap, sigma = {}, {}
    result = synth(e)
    yield "start", e, heap, sigma
    for _ in range(limit):
        if value(e):
            return
        rule, e, after = step(e, heap)
        if rule == "alloc":
            fresh, = after.keys() - heap.keys()
            sigma = {**sigma, fresh: synth(after[fresh], store=sigma)}
        compatible(after, sigma)
        expect(synth(e, store=sigma), result, rule)
        heap = after
        yield rule, e, heap, sigma
    if not value(e):
        raise RuntimeError("observation budget exhausted")


def show(e):
    if isinstance(e, Loc):
        return "ℓ" + str(e.number)
    if e == UNIT:
        return "()"
    if type(e) in (int, bool):
        return str(e).lower()
    tag, *args = e
    if tag == "var":
        return args[0]
    if tag == "lam":
        return f"(λ{args[0]}:{pretty(args[1])}. {show(args[2])})"
    ss = [show(a) for a in args]
    if tag == "if":
        return "if {} then {} else {}".format(*ss)
    if tag == "pair":
        return "({}, {})".format(*ss)
    if len(args) == 1:
        return f"{tag}({ss[0]})"
    sep = " " if tag == "app" else f" {tag} "
    return "(" + sep.join(ss) + ")"
