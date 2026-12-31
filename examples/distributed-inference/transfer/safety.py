"""Safety of a tentative grant. Requests hold pages and slots until completion."""
from argparse import ArgumentParser

HELD = {"A": (1, 0), "B": (0, 1), "C": (1, 1)}
NEED = {"A": (0, 1), "B": (1, 0), "C": (2, 2)}
FREE = (1, 1)


def add(a, b):
    return a[0] + b[0], a[1] + b[1]


def subtract(a, b):
    return a[0] - b[0], a[1] - b[1]


def fits(a, b):
    return a[0] <= b[0] and a[1] <= b[1]


def trial(grant, order="ABC"):
    """Return a trace and unfinished requests. Do not mutate the real allocation."""
    if not fits((0, 0), grant) or not fits(grant, FREE) or not fits(grant, NEED["C"]):
        raise ValueError("grant must fit both free capacity and remaining need")
    if sorted(order) != sorted(HELD):
        raise ValueError("provide a permutation of ABC")
    held, need = HELD.copy(), NEED.copy()
    work = subtract(FREE, grant)
    held["C"] = add(held["C"], grant)
    need["C"] = subtract(need["C"], grant)
    pending = list(order)
    trace = [("grant", work)]
    while pending:
        for name in pending:
            if fits(need[name], work):
                # Borrow the remaining need and return everything at completion.
                work = add(work, held[name])
                pending.remove(name)
                trace.append((name, work))
                break
        else:
            break
    return trace, pending


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--order", default="ABC", help="scan priority, e.g. BAC")
    args = parser.parse_args()
    if sorted(args.order) != sorted(HELD):
        parser.error("--order must be a permutation of ABC")
    for grant in ((0, 0), (1, 0), (0, 1), (1, 1)):
        trace, pending = trial(grant, args.order)
        print("grant C", grant, "free after each event", trace,
              "unfinished " + "".join(pending) if pending else "safe")
