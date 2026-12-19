"""Chapter 20. Policies see the Engine's immutable view, never the stop file."""

import json
from pathlib import Path

from engine.scheduler import choose

ROOT = Path(__file__).resolve().parent
PAGES, ROWS, CHUNK = 512, 256, 128
POLICIES = ("fifo", "decode", "four")


class Planner:
    def __init__(self):
        self.generated = set()

    def __call__(self, ready, free, budget, width, chunk, policy):
        assert all(r.peak is None for r in ready)
        if policy == "four":
            ready = ready[:4]  # admit the oldest four, no extra page reservation
        elif policy == "decode":
            # A selected last input produced one output at the last commit.
            # A preempted sequence must rebuild before regaining priority.
            ready = sorted(ready, key=lambda r: r.name not in self.generated)
        elif policy != "fifo":
            raise ValueError(policy)
        victims, jobs = choose(ready, free, budget, width, chunk, "evict")
        by_name = {r.name: r for r in ready}
        # Unscheduled residents keep their status. An exception aborts the run.
        self.generated.difference_update(victims)
        for n, q in jobs:
            if by_name[n].done + q == by_name[n].known:
                self.generated.add(n)
        self.generated.intersection_update(by_name)
        return victims, jobs


def workloads(part):
    # Every group starts empty. No sample from check, wave, or code enters fit.
    if part == "fit":
        for b in (1, 2, 4, 8):
            for p in (32, 128, 512, 1536):
                yield f"b{b}p{p}", [[0, p, 6] for _ in range(b)]
        for b in (1, 3, 6):
            for p in (32, 95, 273, 1024, 4096):
                yield f"mixed{b}p{p}", [[0, 16, 9]] * b + [[0, p, 3]]
    elif part == "test":
        yield "check", [[0, 23, 14], [0, 1311, 3], [0, 173, 9]]
        # New arrivals on the same synthetic workload family.
        group = [(1088, 4), (45, 17), (56, 6), (401, 9), (71, 5), (1840, 5)]
        yield "wave", [[i * 42, p, g] for i, (p, g) in enumerate(group * 3)]
        yield "code", json.loads((ROOT / "cases/later.json").read_text())["requests"]
    else:
        raise ValueError(part)
