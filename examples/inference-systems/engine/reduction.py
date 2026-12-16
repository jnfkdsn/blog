"""One query head, floating-point reference using only Python's standard library."""

from math import exp, fsum, sqrt


def partial(scores, values):
    if len(scores) != len(values) or (values and not values[0]):
        raise ValueError("expected one nonempty value vector per score")
    if not scores:
        return None
    m = max(scores)
    weights = [exp(x - m) for x in scores]
    u = [
        fsum(w * v for w, v in zip(weights, column, strict=True))
        for column in zip(*values, strict=True)
    ]
    return m, fsum(weights), u


def merge(a, b):
    if a is None:
        return b
    if b is None:
        return a
    m1, l1, u1 = a
    m2, l2, u2 = b
    m = max(m1, m2)
    x, y = exp(m1 - m), exp(m2 - m)
    return m, x * l1 + y * l2, [x * v + y * w for v, w in zip(u1, u2, strict=True)]


def result(state):
    if state is None:
        raise ValueError("no visible keys")
    _, mass, u = state
    return [x / mass for x in u]


def attend(q, pages):
    state = None
    for keys, values in pages:
        scores = [
            fsum(x * y for x, y in zip(q, key, strict=True)) / sqrt(len(q))
            for key in keys
        ]
        state = merge(state, partial(scores, values))
    return result(state)
