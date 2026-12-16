"""Hand-written source trees used by the CFG and MLIR experiments."""


def source(first):
    return [
        (2, "if", "c", [first, (4, "discard", ("outside", "x"))]),
        (6, "return", "x"),
    ]


CHOOSE = [(2, "if", "c", [(3, "assign", "x", ("+", "x", 1))]),
          (5, "return", "x")]
GUARD = ("&&", "c", (">", ("outside", "x"), 0))
GUARDED = [(2, "if", GUARD, [(3, "return", 1)]), (5, "return", 0)]
# Step over 2, stop before 4. Nothing after continue/break executes this round.
SCAN = [
    (2, "var", "i", 0),
    (3, "while", ("<", "i", "x"), [
        (4, "assign", "i", ("+", "i", 1)),
        (5, "if", ("<", "i", 3), [
            (6, "if", (">", "i", 1), [(6, "continue")])]),
        (8, "if", (">", "i", 3), [(8, "break")]),
        (9, "discard", ("outside", "i"))]),
    (11, "return", "i")]
