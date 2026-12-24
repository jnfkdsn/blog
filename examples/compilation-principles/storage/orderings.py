"""Whole tasks are atomic in this model. GPU experiments order conflicting accesses."""

from itertools import permutations

# P prepares t, C consumes t, D downloads t, Y downloads y, R replaces t.
EDGES = ("PC", "PD", "CY", "CR", "DR")


def orders(edges):
    # Every permutation must pass the same constraints, even for a one-shot iterator.
    edges = tuple(edges)
    for order in permutations("PCDYR"):
        if all(order.index(a) < order.index(b) for a, b in edges):
            yield "".join(order)


def observe(order):
    for op in order:
        if op == "P":
            t = (3, -1, 1)
        elif op == "C":
            y = tuple(x - max(t) for x in t)
        elif op == "D":
            ht = t
        elif op == "Y":
            hy = y
        elif op == "R":
            t = (9, 9, 9)
    return hy, ht


def pipeline(batches, slots, times=(2, 3, 2)):
    """Three independent serial engines. Slot is held from input through download."""
    if batches < 0 or slots < 1 or len(times) != 3 or min(times) <= 0:
        raise ValueError("invalid model")
    free = [0] * slots
    available = [0] * 3
    for i in range(batches):
        ready = free[i % slots]
        spans = []
        for stage, duration in enumerate(times):
            start = max(available[stage], ready)
            ready = available[stage] = start + duration
            spans.append((start, ready))
        free[i % slots] = ready
        yield spans


if __name__ == "__main__":
    for edges in (EDGES, EDGES[:-1], EDGES[:-1] + ("RD",)):
        print("edges", *edges)
        for order in orders(edges):
            print(order, observe(order))
    for slots in (1, 2, 3):
        print("slots", slots)
        for i, spans in enumerate(pipeline(5, slots)):
            print(i, *spans)
