"""Chapter 8. Pure expressions over exact integers. Tuples are expression trees."""
X = ((1, -2), (0, 3))
W = ((1, 2), (-1, 1))
START = ("affine", "x", "w", ("add", 1, 2))


def evaluate(e):
    if type(e) is int:
        return e
    if e == "x":
        return X
    if e == "w":
        return W
    op, *children = e
    args = [evaluate(v) for v in children]
    if op == "add":
        left, right = args
        if type(left) is int:
            return left + right
        return tuple(tuple(v + right for v in row) for row in left)
    if op == "relu":
        return tuple(tuple(max(0, v) for v in row) for row in args[0])
    if op not in ("affine", "library", "mm", "dots"):
        raise ValueError(op)
    a, b, *bias = args
    shift = bias[0] if bias else 0
    return tuple(tuple(sum(row[k] * b[k][j] for k in range(len(b))) + shift
                       for j in range(len(b[0]))) for row in a)


def change(e, rule):
    """One bottom-up pass. New operations are visited only on a later pass."""
    if type(e) is not tuple:
        return e
    op, *children = e
    args = tuple(change(v, rule) for v in children)
    if rule == "fold" and op == "add" and all(type(v) is int for v in args):
        return sum(args)
    if rule == "select" and op == "affine" and type(args[2]) is int:
        return ("library", *args)
    if rule == "split" and op == "affine":
        x, w, b = args
        return ("add", ("mm", x, w), b)
    if rule == "combine" and op == "add":
        left, right = args
        if type(left) is tuple and left[0] == "mm":
            return ("affine", *left[1:], right)
    if rule == "lower" and op == "mm":
        return ("dots", *args)
    if rule == "zero" and op == "add" and args[1] == 0:
        return args[0]
    return (op, *args)


def pipeline(expr, *rules):
    for rule in rules:
        expr = change(expr, rule)
    return expr


def relu(v):
    return [max(0, x) for x in v]


def two_outputs(kind):
    a = relu([-2, 3])
    b = {"source": lambda: relu(a), "reuse": lambda: a, "copy": lambda: a.copy()}[kind]()
    return a, b


if __name__ == "__main__":
    for name in ("source", "reuse", "copy"):
        a, b = two_outputs(name)
        print(name, a, b, "before")
        a[0] = 99
        print(name, a, b, "after")
    for rules in (("fold", "select"), ("split", "fold", "select", "lower"),
                  ("select", "fold"), ("select", "fold", "select")):
        out = pipeline(START, *rules)
        print(" ".join(rules), "->", out, evaluate(out))
    z = ("affine", "x", "w", ("add", 1, -1))
    print("zero bias ->", pipeline(z, "split", "fold", "zero"))
    first = change(START, "split")
    print("round trip", first, change(first, "combine") == START)
