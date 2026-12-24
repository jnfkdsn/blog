"""Small, serial schedules. One unit of memory can stand for a whole tensor."""
from dataclasses import dataclass

# input and parameter storage is constant and excluded
NEED = {"a": "", "b": "a", "c": "b", "d": "c", "e": "ad"}
SIZE = dict(a=4, b=1, c=6, d=1, e=1)
KEEP = (("", "a"), ("a", "b"), ("ab", "c"), ("ac", "d"), ("ad", "e"))
REDO = (("", "a"), ("a", "b"), ("b", "c"), ("c", "d"), ("d", "ae"))
EARLY = REDO[:3] + (("c", "ad"), ("ad", "e"))


@dataclass(frozen=True)
class Event:
    stage: int
    op: str
    live: str
    space: int


def simulate(plan):
    available = set()
    events = []
    for t, (saved, ops) in enumerate(plan, 1):
        live = set(saved)
        if not live <= available:
            raise ValueError(f"stage {t} cannot retain {live - available}")
        if ops != "".join(sorted(set(ops))) or not set(ops) <= NEED.keys():
            raise ValueError("each stage computes a topologically ordered subset")
        future = set(plan[t][0]) if t < len(plan) else {"e"}
        for j, op in enumerate(ops):
            if not set(NEED[op]) <= live or op in live:
                raise ValueError(f"stage {t} cannot compute {op} from {live}")
            live.add(op)  # allocate output before releasing the inputs
            events.append(Event(t, op, "".join(sorted(live)), sum(SIZE[i] for i in live)))
            live.intersection_update(future.union(*(NEED[v] for v in ops[j + 1:])))
        available = live
    if "e" not in available:
        raise ValueError("no final result")
    return events


if __name__ == "__main__":
    for name, plan in (("keep", KEEP), ("redo", REDO), ("early", EARLY)):
        trace = simulate(plan)
        print(name, "peak", max(e.space for e in trace), "operations", len(trace))
        for e in trace:
            print(" ", e.stage, e.op, e.live, e.space)
