"""Which operation can safely be run again after a path check fails?"""
from layer import A, B, C, BIAS, W, build, reference

D = [[1, -2, 3], [0.75, 0, 0.25]]


def source(x, w, b, events):
    t, y = reference(x, w, b)
    events.append("scored")
    if t[1][1] >= 0:
        return y, None
    return y, t


def host(layer, x, w, b, events, *, restart=False):
    t, y = layer(x, w, b)
    events.append("scored")
    if t[1][1] >= 0:
        return y, None
    if restart:                       # deliberate error, for comparison
        return source(x, w, b, events)
    return y, t


if __name__ == "__main__":
    layer = build(2, 3, 2, both=True)
    for label, x in zip("ABCD", (A, B, C, D)):
        expected = source(x, W, BIAS, [])
        for restart in (False, True):
            events = []
            out = host(layer, x, W, BIAS, events, restart=restart)
            print(label, "restart" if restart else "resume",
                  "y11", out[0][1][1], "extra", None if out[1] is None else out[1][1][1], events)
            assert out == expected
            assert events == ["scored"] * (1 + int(label in "AC" and restart))
