"""Immutable per-turn view. No model, future arrivals, or sampling state."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Ready:
    name: str
    done: int  # length of valid KV
    known: int  # inputs already known, including committed outputs
    held: int  # exclusive pages
    peak: int | None = None  # public upper bound, supplied only to reserve


def count(n, width):
    return (n + width - 1) // width


def completion_order(ready, free):
    """Exclusive pages, monotone growth, no eviction. Exact for fixed lengths."""
    left = list(ready)
    order = []
    while left:
        first = next((r for r in left if r.peak - r.held <= free), None)
        if first is None:
            return None
        order.append(first.name)
        free += first.held
        left.remove(first)
    return order


def choose(ready, free, budget, width, chunk, policy="evict"):
    """Propose victims and ordered (request, number of input rows) pairs.

    ready is already in priority order. Do not borrow a page from a request
    which is only *expected* to finish at the end of this turn.
    """
    if min(budget, width, chunk) < 1 or policy not in {"evict", "wait", "reserve"}:
        raise ValueError("bad scheduling parameters")
    victims, jobs = [], []
    if policy == "reserve":
        slack = free - sum(r.peak - r.held for r in ready if r.held)
    for i, r in enumerate(ready):
        if not budget:
            break
        if r.name in victims:
            continue
        if policy == "reserve" and not r.held:
            if r.peak > slack:
                continue
            slack -= r.peak
        # Only reclaim if the next position cannot fit. Later requests
        # have not yet won a place in this turn.
        if policy == "evict" and not free and r.done == r.held * width:
            victim = next(
                (
                    s
                    for s in reversed(ready[i + 1 :])
                    if s.held and s.name not in victims
                ),
                None,
            )
            if victim:
                victims.append(victim.name)
                free += victim.held
        room = (r.held + free) * width - r.done
        q = min(r.known - r.done, budget, chunk, room)
        if q:
            jobs.append((r.name, q))
            free -= count(r.done + q, width) - r.held
            budget -= q
    return victims, jobs


def validate(ready, free, budget, width, chunk, victims, jobs):
    """Validate an entire proposal before changing anyone's table."""
    available = {r.name: r for r in ready}
    for name in victims:
        if name not in available or not available[name].held:
            raise ValueError("invalid victim")
        free += available.pop(name).held
    for name, q in jobs:
        if name not in available or type(q) is not int:
            raise ValueError("bad or duplicate member")
        r = available.pop(name)
        if not 1 <= q <= min(r.known - r.done, budget, chunk):
            raise ValueError("row budget or unknown input")
        free -= count(r.done + q, width) - r.held
        if free < 0:
            raise ValueError("page budget")
        budget -= q
    if not jobs and victims:
        raise ValueError("eviction with no work")
