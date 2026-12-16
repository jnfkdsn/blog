"""Shadowing, assignment and errors in a hand-written tree."""
from toycc.frontend.tree import bind, run
from experiments.control_flow.inputs import source


if __name__ == "__main__":
    for op, expected in [("var", 10), ("assign", 7)]:
        code = bind(source((3, op, "x", 7)))
        print(op, code)
        for c in (True, False):
            result = run(code, c, 10)
            print(" ", c, result)
            assert result == ((expected, [7]) if c else (10, []))
    init = bind(source((3, "var", "x", ("+", "x", 1))))
    assert run(init, True, 10) == (10, [11])
    for wrong in [source((3, "var", "x", "c")),
                  source((3, "assign", "y", 7)),
                  [(2, "if", "x", []), (3, "return", "x")]]:
        try:
            bind(wrong)
        except ValueError as error:
            print(error)
        else:
            raise AssertionError("invalid program accepted")

    partial = bind([(2, "if", "c", [(2, "return", 7)])])
    assert run(partial, True, 10) == (7, [])
    try:
        run(partial, False, 10)
    except ValueError as error:
        assert str(error) == "missing return"
        print(error)
    else:
        raise AssertionError("expected failure along the false branch")

    left, right = ("outside", 3), ("+", "x", 1)
    for a, b, expected in [(left, right, [3]), (right, left, [])]:
        code = bind([(2, "return", ("+", a, b))])
        observed = run(code, True, 2**31 - 1)
        print(observed)
        assert observed == ("overflow", expected)
