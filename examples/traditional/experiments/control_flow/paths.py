"""Trace paths in hand-written graphs and compare observable calls."""
from toycc.ir.paths import run


CHOOSE = {
    "A": [("br", "c", "T", "F")],
    "T": [("inc", "x"), ("jump", "J")],
    "F": [("jump", "J")],
    "J": [("ret", "x")],
}
EARLY = {
    "A": [("br", "c", "T", "F")],
    "T": [("ret", "x")],
    "F": [("jump", "J")],
    "J": [("call", "v", "x"), ("ret", "v")],
}
BOTH = {
    "A": EARLY["A"],
    "T": EARLY["T"],
    "F": EARLY["J"],
}
GUARDED = {
    "A": [("br", "c", "R", "F")],
    "R": [("call", "v", "x"), ("lt", "ok", 0, "v"), ("br", "ok", "T", "F")],
    "T": [("ret", 1)],
    "F": [("ret", 0)],
}
# Fault injection: compute the right operand unconditionally.
EAGER = {
    **GUARDED,
    "A": [("call", "v", "x"), ("br", "c", "R", "F")],
    "R": GUARDED["R"][1:],
}
REPEAT = {
    "A": [("set", "i", 0), ("jump", "H")],
    "H": [("lt", "more", "i", "n"), ("br", "more", "B", "X")],
    "B": [("inc", "x"), ("inc", "i"), ("jump", "H")],
    "X": [("ret", "x")],
}


if __name__ == "__main__":
    for name, graph in [("choose", CHOOSE), ("early", EARLY), ("both", BOTH),
                        ("guarded", GUARDED), ("eager", EAGER)]:
        for c in (True, False):
            v, events, path = run(graph, c=c, x=10)
            print(name, c, "->".join(path), v, events)
    for n in range(3):
        v, events, path = run(REPEAT, n=n, x=10)
        print("repeat", n, "->".join(path), v, events)

    for x in (-3, 0, 10, 41):
        for c in (True, False):
            assert run(CHOOSE, c=c, x=x)[:2] == (x + int(c), [])
            for graph in (EARLY, BOTH):
                assert run(graph, c=c, x=x)[:2] == (x, [] if c else [x])
            assert run(GUARDED, c=c, x=x)[:2] == (int(c and x > 0), [x] if c else [])
            assert run(EAGER, c=c, x=x)[:2] == (int(c and x > 0), [x])
        for n in range(6):
            assert run(REPEAT, n=n, x=x)[:2] == (x + n, [])
    assert run(CHOOSE, c=False, x=2**31 - 1)[0] == 2**31 - 1
    assert run(CHOOSE, c=True, x=2**31 - 1)[0] == "overflow"
