"""A tiny, pure, untyped language. Use the constructors on well-formed syntax (Python 3.10+)."""
FAIL, LOOP = "fail", "loop"


def add(left, right):
    return ("+", left, right)


def choice(test, yes, no):
    return ("if", test, yes, no)


def var(name):
    return ("var", name)


def fun(param, body):
    return ("fun", param, body)


def app(fn, arg):
    return ("app", fn, arg)


def let(name, rhs, body):
    return app(fun(name, body), rhs)


def rec(name, param, body):
    if name == param:
        raise ValueError("the function and its parameter need distinct names")
    return ("rec", name, param, body)


def zero(arg):
    return ("zero", arg)


def scalar(e):
    return type(e) in (int, bool)


def function(e):
    return isinstance(e, tuple) and e[0] in ("fun", "rec")


def value(e):
    return scalar(e) or function(e)


def show(e):
    if type(e) is bool:
        return str(e).lower()
    if type(e) is int or isinstance(e, str):
        return str(e)
    tag, *xs = e
    if tag == "var":
        return xs[0]
    if tag == "fun":
        return f"(λ{xs[0]}. {show(xs[1])})"
    if tag == "rec":
        return f"(rec {xs[0]}({xs[1]}). {show(xs[2])})"
    args = list(map(show, xs))
    if tag == "zero":
        return f"zero({args[0]})"
    if tag == "if":
        return "(if {} then {} else {})".format(*args)
    if tag == "+":
        return "({} + {})".format(*args)
    if tag == "app":
        return "({} {})".format(*args)
    raise ValueError(e)


def names(e, *, free=True):
    if not isinstance(e, tuple):
        return set()
    if e[0] == "var":
        return {e[1]}
    if function(e):
        body = names(e[-1], free=free)
        bound = set(e[1:-1])
        return body - bound if free else body | bound
    return set().union(*(names(child, free=free) for child in e[1:]))


def subst(e, mapping):
    """Simultaneous substitution. Insert each replacement as is, without another pass over it."""
    if not mapping or not isinstance(e, tuple):
        return e
    if e[0] == "var":
        return mapping.get(e[1], e)
    if not function(e):
        return (e[0], *(subst(child, mapping) for child in e[1:]))
    bound = list(e[1:-1])
    body = e[-1]
    needed = names(body) - set(bound)
    active = {k: v for k, v in mapping.items() if k in needed}
    avoid = set().union(*(names(v) for v in active.values()))
    taken = names(e, free=False) | avoid | set(mapping)
    for i, x in enumerate(bound):
        if x in avoid:
            fresh = x + "'"
            while fresh in taken:
                fresh += "'"
            body = subst(body, {x: var(fresh)})
            bound[i] = fresh
            taken.add(fresh)
    return (e[0], *bound, subst(body, active))
