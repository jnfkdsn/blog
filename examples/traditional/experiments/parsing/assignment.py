"""Definite assignment on resolved names, independent of the source grammar.
Only normal exits are represented. None means no such exit, not an empty set.
Conditions have no assignments. A loop test may already fail on entry.
"""


def merge(left, right):
    if left is None:
        return right
    if right is None:
        return left
    return left & right


def check(code, assigned=frozenset()):
    for op, *args in code:
        if assigned is None:
            break
        if op == "write":
            assigned = assigned | {args[0]}
        elif op == "read":
            if args[0] not in assigned:
                raise ValueError(f"{args[0]} may be uninitialized")
        elif op == "if":
            assigned = merge(check(args[0], assigned), check(args[1], assigned))
        elif op == "return":
            assigned = None
        elif op == "while":
            # Writes only add facts. Every later iteration has at least
            # the entry facts, but no iteration is guaranteed.
            check(args[0], assigned)
        else:
            raise ValueError(op)
    return assigned


if __name__ == "__main__":
    write, read, stop = [("write", "y")], [("read", "y")], [("return",)]
    for name, code in [
        ("empty else", [("if", write, [])]),
        ("returning else", [("if", write, stop)]),
        ("both return", [("if", stop, stop)]),
        ("zero iterations", [("while", write)]),
    ]:
        try:
            facts = check(code + read)
            print(name, "unreachable" if facts is None else sorted(facts))
        except ValueError as e:
            print(name, e)
