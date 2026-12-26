"""Late speculation with an observable prefix and exact integer arithmetic.

Memory has a counter cell and an index cell which may coincide. The table
is immutable and disjoint. 'events' records one visible emission per ticket.
"""
from dataclasses import dataclass


@dataclass(frozen=True)
class Frame:
    pc: str
    ticket: int
    index: int


def issue(mem, index_pos, events):
    ticket = mem[0]
    mem[0] += 1
    events.append(ticket)
    return mem[index_pos]


def finish(frame, table):
    if frame.pc != "lookup":
        raise ValueError("expected the point after reading index")
    i = frame.index
    return ("value", table[i]+frame.ticket) if 0 <= i < len(table) else ("bounds",)


def generic(mem, index_pos, events, table):
    ticket = mem[0]
    i = issue(mem, index_pos, events)
    return finish(Frame("lookup", ticket, i), table)


def dispatch(count, index, policy, *, aliased=False, table=(10, 20, 30)):
    if not table:
        raise ValueError("fast table must have a first element")
    if aliased and count != index:
        raise ValueError("same slot has only one initial value")
    mem, pos = ([count], 0) if aliased else ([count, index], 1)
    events = []
    if policy == "generic" or (policy == "early" and (aliased or mem[pos] != 0)):
        route = "generic" if policy == "generic" else "miss -> entry"
        answer = generic(mem, pos, events, table)
    elif policy in {"early", "late", "restart", "forget"}:
        # The optimized version keeps only the updated counter and the index.
        i = issue(mem, pos, events)
        if i == 0 or policy == "early":
            route, answer = "fast", ("value", table[0]+mem[0]-1)
        elif policy == "restart":
            route, answer = "wrong -> entry", generic(mem, pos, events, table)
        else:
            ticket = mem[0] if policy == "forget" else mem[0]-1
            frame = Frame("lookup", ticket, i)
            route, answer = frame, finish(frame, table)
    else:
        raise ValueError(policy)
    return (answer, tuple(mem), tuple(events)), route


if __name__ == "__main__":
    for count, index, aliased in ((4, 0, False), (4, 1, False), (4, 3, False), (0, 0, True)):
        print("input", count, index, "shared", aliased)
        for policy in ("generic", "early", "late", "restart", "forget"):
            print(" ", policy, *dispatch(count, index, policy, aliased=aliased))
