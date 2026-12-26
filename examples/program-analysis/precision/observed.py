"""A source-level interpretation of the graph. The graph is written by hand."""
from copy import deepcopy
from support import compile_files, dump, run, View, effects, show, verify
from demand import Session
from writers import loop, names


def program():
    return compile_files("../memory/gather.toy", "../precision/watch.toy")


def execute(module, same, flag, n):
    mem = [0, 0]
    q = View(mem, 0, 1)
    dst = View(mem, 0 if same else 1, 1)
    return run(module, "observe", q, dst, flag, n)


def redirect(fs, module):
    # Mutate only the known, direct call in observe. Reuse the same arguments.
    edited = deepcopy(module)
    changed = 0
    for block in edited["observe"].graph.values():
        for i, row in enumerate(block):
            if row[0] == "invoke" and row[2] == "put":
                block[i] = ("invoke", row[1], "skip", *row[3:])
                changed += 1
    if changed != 1:
        raise ValueError("expected a single put")
    verify(fs["observe"], edited["observe"])
    return edited


def report():
    fs, module = program()
    print("put", show(effects(fs, module)[0]["put"]))
    dump(module["observe"])
    for same, action in ((False, "pass"), (True, "store")):
        answer = Session(loop(action)).ask("Q").facts
        print("same", same, "writers", names(answer))
        for flag in (-1, 1):
            for n in (0, 1, 2):
                value, events, blocks = execute(module, same, flag, n)
                print(flag, n, value, events, *blocks)
    print("unknown overlap", names(Session(loop("may")).ask("Q").facts))


    edited = redirect(fs, module)
    print("skip", show(effects(fs, edited)[0]["skip"]))
    for version, body in (("put", module), ("skip", edited)):
        print(version, "same True flag -1 n 1", execute(body, True, -1, 1))


if __name__ == "__main__":
    report()
