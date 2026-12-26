"""Constructed client observations in ms. No hardware timings or generated images."""

from dataclasses import dataclass, replace
from math import cos, pi

# Each entry is (logical request, ms of arrival, allowed delay, expected final object).
# The three tasks are different. A bundle of two vectors needs both document IDs.
TASKS = {
    "B": (0, 30, {"b1", "b2"}),
    "C": (10, 30, {"c1"}),
    "V": (0, 100, {"text.end"}),
    "D": (10, 100, {"sample.end"}),
}


@dataclass(frozen=True)
class Event:
    # text.end denotes an ordered, complete reply verified at the client.
    at: int
    job: str
    object: str
    valid: bool = True


FIRST = [
    Event(18, "B", "b1"),
    Event(19, "B", "b1"),
    Event(20, "B", "b2"),
    Event(32, "C", "c1", False),
    Event(52, "C", "c1"),
    Event(38, "V", "text.first"),
    Event(108, "V", "text.end"),
    Event(92, "D", "sample.end"),
]
SECOND = [
    replace(e, at=t) for e, t in zip(FIRST, [18, 19, 39, 24, 36, 57, 95, 112], strict=True)
]


def finish(events, job, expected):
    remaining = set(expected)
    for e in sorted(events, key=lambda e: e.at):
        if e.job == job and e.valid:
            remaining.discard(e.object)
            if not remaining:
                return e.at
    return None


def evaluate(events, deadline):
    ontime = []
    for job, (start, limit, expected) in TASKS.items():
        t = finish(events, job, expected)
        first = finish(events, job, {"text.first"})
        print(
            job,
            "delay",
            t - start if t is not None else "-",
            "first",
            first - start if first is not None else "-",
        )
        if t is not None and t - start <= (deadline if job == "V" else limit):
            ontime.append(job)
    print("on time", *ontime)
    return ontime


if __name__ == "__main__":
    # Both D services implement the same eight equal-angle steps.
    error = 1 - cos(pi / 16) ** 8
    print("D population W2", round(error, 7))
    assert error < 0.15
    assert finish(FIRST[:2], "B", TASKS["B"][2]) is None
    for plan in (FIRST, SECOND):
        for deadline in (100, 110):
            print("plan", 1 if plan is FIRST else 2, "V deadline", deadline)
            done = evaluate(plan, deadline)
            if deadline == 100:
                e = sum(x in done for x in ("B", "C")) / 2
                v = float("V" in done)
                d = float("D" in done)
                print("class weights (E,V,D)=(.25,.50,.25)", 0.25 * e + 0.50 * v + 0.25 * d)
