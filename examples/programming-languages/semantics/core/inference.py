"""Ch. 6: first-order unification, let-polymorphism and the value restriction.

One Infer object per input term. A single, eagerly composed substitution is
shared by the recursive calls. This is a traceable version of the equations of W.
"""
from dataclasses import dataclass

from core.effects import UNIT
from core.typing_rules import BOOL, INT, ONE, TypingError, arrow, product, ref_type, pretty


@dataclass(frozen=True, order=True)
class TV:
    number: int

    def __str__(self):
        return chr(ord("a") + self.number) if self.number < 26 else f"t{self.number}"


def ftv(t):
    if isinstance(t, TV):
        return {t}
    if isinstance(t, tuple):
        return set().union(*(ftv(child) for child in t[1:]))
    return set()


def apply(sub, t):
    """Simultaneous substitution. Normalization happens at composition time."""
    if isinstance(t, tuple):
        return (t[0], *(apply(sub, a) for a in t[1:]))
    return sub.get(t, t)


def compose(later, earlier):
    """Apply earlier first. In the overlap its image must be transformed too."""
    return {**later, **{v: apply(later, t) for v, t in earlier.items()}}


def unifier(left, right, log=None, snapshot=None):
    """Return a most general unifier or raise TypingError. No mutation of input types."""
    pending = [(left, right)]
    sub = {}
    while pending:
        a, b = (apply(sub, t) for t in pending.pop())
        if a == b:
            continue
        if isinstance(b, TV) and not isinstance(a, TV):
            a, b = b, a
        if isinstance(a, TV):
            if a in ftv(b):
                raise TypingError(f"occurs check: {a} in {pretty(b)}")
            sub = compose({a: b}, sub)
            if snapshot is not None:
                snapshot(sub)
            if log is not None:
                log.append(f"bind {a} := {pretty(b)}")
        elif isinstance(a, tuple) and isinstance(b, tuple) and a[0] == b[0]:
            pending.extend(reversed(list(zip(a[1:], b[1:], strict=True))))
        else:
            raise TypingError(f"cannot unify {pretty(a)} with {pretty(b)}")
    return sub


@dataclass(frozen=True)
class Scheme:
    bound: tuple
    body: object

    def __str__(self):
        prefix = "forall " + " ".join(map(str, self.bound)) + ". " if self.bound else ""
        return prefix + pretty(self.body)


def bind(x, rhs, body):
    # Retain let until after inference; terms.let already desugars it into application.
    return ("let", x, rhs, body)


def erase_let(t):
    """To run the reference counterexample using the two chapter 4 interpreters."""
    from core.terms import let
    if not isinstance(t, tuple):
        return t
    if t[0] == "let":
        return let(t[1], erase_let(t[2]), erase_let(t[3]))
    return (t[0], *(erase_let(a) for a in t[1:]))


def syntactic_value(t):
    if type(t) in (int, bool) or t == UNIT:
        return True
    if not isinstance(t, tuple):
        return False
    return t[0] == "fun" or (t[0] == "pair" and all(map(syntactic_value, t[1:])))


class Infer:
    def __init__(self, *, restrict=True):
        self.restrict = restrict
        self.next_id = 0
        self.sub = {}
        self.log = []

    def fresh(self):
        v = TV(self.next_id)
        self.next_id += 1
        return v

    def view(self, t):
        return apply(self.sub, t)

    def equate(self, a, b):
        a, b = self.view(a), self.view(b)
        self.log.append(f"solve {pretty(a)} = {pretty(b)}")
        step = unifier(a, b, self.log)
        self.sub = compose(step, self.sub)

    def instantiate(self, scheme):
        # Fresh names and applying the substitution only to free variables
        # keep the scheme's binders distinct from unknowns in the environment.
        fresh = {v: self.fresh() for v in scheme.bound}
        return self.view(apply(fresh, scheme.body))

    def generalize(self, rhs, t, env):
        t = self.view(t)
        if self.restrict and not syntactic_value(rhs):
            return Scheme((), t)
        outside = set()
        for scheme in env.values():
            for v in ftv(scheme.body).difference(scheme.bound):
                outside.update(ftv(self.view(v)))
        return Scheme(tuple(sorted(ftv(t) - outside)), t)

    def infer(self, e, env=None):
        """Infer one term, optionally under an external name-to-Scheme mapping."""
        if env is None:
            env = {}
        # Reserve the caller's variables once, before a lambda or an
        # instantiation can generate a variable with the same identity.
        for scheme in env.values():
            for v in ftv(scheme.body).union(scheme.bound):
                self.next_id = max(self.next_id, v.number + 1)
        return self._infer(e, env)

    def _infer(self, e, env):
        if type(e) is int:
            return INT
        if type(e) is bool:
            return BOOL
        if e == UNIT:
            return ONE
        if not isinstance(e, tuple):
            raise TypingError(f"outside the fragment: {e}")
        tag, *xs = e
        if tag == "var":
            if xs[0] not in env:
                raise TypingError(f"unbound {xs[0]}")
            t = self.instantiate(env[xs[0]])
            self.log.append(f"use {xs[0]} : {pretty(t)}")
            return t
        if tag == "fun":
            x, body = xs
            a = self.fresh()
            b = self._infer(body, {**env, x: Scheme((), a)})
            return self.view(arrow(a, b))
        if tag == "let":
            x, rhs, body = xs
            t = self._infer(rhs, env)
            scheme = self.generalize(rhs, t, env)
            self.log.append(f"let {x} : {scheme}")
            return self._infer(body, {**env, x: scheme})

        def visit(child):
            return self._infer(child, env)

        if tag == "app":
            f, arg = map(visit, xs)
            result = self.fresh()
            self.equate(f, arrow(arg, result))
            return self.view(result)
        if tag == "if":
            self.equate(visit(xs[0]), BOOL)
            yes, no = visit(xs[1]), visit(xs[2])
            self.equate(yes, no)
            return self.view(yes)
        if tag in ("+", "zero"):
            for child in xs:
                self.equate(visit(child), INT)
            return INT if tag == "+" else BOOL
        if tag == "pair":
            return self.view(product(visit(xs[0]), visit(xs[1])))
        if tag in ("fst", "snd"):
            p = visit(xs[0])
            a, b = self.fresh(), self.fresh()
            self.equate(p, product(a, b))
            return self.view(a if tag == "fst" else b)
        if tag == "ref":
            return ref_type(visit(xs[0]))
        if tag == "!":
            p = visit(xs[0])
            a = self.fresh()
            self.equate(p, ref_type(a))
            return self.view(a)
        if tag == ":=":
            p, value = map(visit, xs)
            self.equate(p, ref_type(value))
            return ONE
        if tag == ";":
            visit(xs[0])
            return visit(xs[1])
        raise TypingError(f"outside the fragment: {tag}")
