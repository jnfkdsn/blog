"""One step by evaluation context and substitution. A frame has one hole."""
from core.terms import FAIL, LOOP, function, value, subst


def plug(frame, part):
    return tuple(part if x is None else x for x in frame)


def fill(frames, part):
    for frame in reversed(frames):
        part = plug(frame, part)
    return part


def focus(e):
    """Decompose into outer-to-inner frames and the next local operation or obstruction."""
    frames = []
    while not value(e) and isinstance(e, tuple):
        tag, *parts = e
        if tag in ("+", "app"):
            first = next((i for i, x in enumerate(parts) if not value(x)), None)
        elif tag in ("if", "zero"):
            first = None if value(parts[0]) else 0
        else:
            break
        if first is None:
            break
        e = parts[first]
        parts[first] = None
        frames.append((tag, *parts))
    return frames, e


def contract(e):
    """Try a root computation only. None means no such rule applies here.

    split handles strict failure propagation and evaluation under a context.
    False and 0 are both valid results.
    """
    if e == LOOP:
        return LOOP
    if not isinstance(e, tuple):
        return None
    tag, *args = e
    if tag == "+" and all(type(x) is int for x in args):
        return args[0] + args[1]
    if tag == "if" and type(args[0]) is bool:
        return args[1] if args[0] else args[2]
    if tag == "zero" and type(args[0]) is int:
        return args[0] == 0
    if tag == "app" and function(args[0]) and value(args[1]):
        fn, v = args
        mapping = {fn[-2]: v}
        if fn[0] == "rec":
            mapping[fn[1]] = fn
        return subst(fn[-1], mapping)
    return None


def split(e):
    frames, part = focus(e)
    if part == FAIL and frames:
        # Propagate out of exactly one strict frame, never across an unchosen branch.
        return frames[:-1], plug(frames[-1], FAIL), FAIL
    return frames, part, contract(part)


def step(e):
    frames, _, result = split(e)
    return None if result is None else fill(frames, result)


def trace(e, limit=80):
    if limit < 0:
        raise ValueError(limit)
    path = [e]
    while True:
        result = step(e)
        if result is None:
            state = "value" if value(e) else "error" if e == FAIL else "stuck"
            return state, path
        if len(path) > limit:
            return "limit", path
        e = result
        path.append(e)
