"""One owner per request, serial decisions and synchronous device calls."""

from dataclasses import dataclass, field
from .rows import plan_rows, selected
from .scheduler import Ready, choose, count, validate


@dataclass
class Request:
    name: str  # never reused within this run
    prompt: list
    limit: int
    targets: tuple = ()
    outputs: list = field(default_factory=list)
    scored: set = field(default_factory=set)

    @property
    def known(self):
        return self.prompt + self.outputs

    def peak(self, width):
        return count(len(self.prompt) + self.limit - 1, width)


class Engine:
    """This baseline has no prefix sharing or in-flight readers between turns."""

    def __init__(self, backend, budget, chunk, policy, planner=choose):
        self.backend = backend
        self.pool = backend.pool
        self.budget, self.chunk, self.policy = budget, chunk, policy
        self.planner = planner
        self.active = {}  # insertion order is arrival order
        self.seen = set()

    def accept(self, request):
        name = request.name
        if not name or name in self.seen or not request.prompt or request.limit < 1:
            raise ValueError("empty request, invalid limit or reused identity")
        if len(set(request.targets)) != len(request.targets) or any(
            not 0 < t < len(request.prompt) for t in request.targets
        ):
            raise ValueError("invalid prompt targets")
        self.seen.add(name)
        if request.peak(self.pool.width) > len(self.pool.refs):
            return False
        self.pool.open(name)
        self.active[name] = request
        return True

    def drop(self, name):
        self.pool.drop(name)
        del self.active[name]

    def view(self, show_peak=False):
        items = []
        for name, r in self.active.items():
            table = self.pool.current(name)
            items.append(
                Ready(
                    name,
                    table.length,
                    len(r.prompt) + len(r.outputs),
                    len(table.pages),
                    r.peak(self.pool.width) if show_peak else None,
                )
            )
        return tuple(items)

    def turn(self):
        """Compute a decision, execute one batch, then commit each result once.

        The caller owns termination, delivery, cancellation and final release.
        A model failure stops this run. No partial new output is committed.
        """
        pool = self.pool
        args = (
            self.view(self.policy == "reserve"),
            len(pool.free()),
            self.budget,
            pool.width,
            self.chunk,
        )
        victims, jobs = self.planner(*args, self.policy)
        validate(*args, victims, jobs)
        if not jobs:
            return None
        reclaimed = [p for n in victims for p in pool.current(n).pages]
        for name in victims:
            pool.drop(name)
            pool.open(name)
        order, inputs, prefixes = [], {}, {}
        for name, q in jobs:
            r = self.active[name]
            start = pool.current(name).length
            end = start + q
            known = r.known
            order.append(name)
            prefixes[name] = known[:end]
            inputs[name] = dict(
                past=start,
                input=known[start:end],
                score=[
                    t for t in r.targets if t not in r.scored and start <= t - 1 < end
                ],
                next=end == len(known),
            )
        plan = plan_rows(order, inputs)
        take = selected(plan)
        plan["targets"] = [self.active[n].prompt[t] for n, t, _ in plan["score"]]
        # Honor earlier offers of already free frames. Reclaimed pages
        # become available only after those frames in allocation order.
        previous = pool.order
        if reclaimed:
            pool.order = [p for p in previous if p not in reclaimed] + reclaimed
        try:
            tokens, scores, evidence = self.backend.run(prefixes, plan, take)
        finally:
            pool.order = previous
        if set(tokens) != set(plan["next"]) or len(scores) != len(plan["score"]):
            raise ValueError("missing or extra results")
        emitted, scored = [], []
        for (name, target, row), value in zip(plan["score"], scores, strict=True):
            self.active[name].scored.add(target)
            scored.append([row, name, target, value])
        for name, row in plan["next"].items():
            r = self.active[name]
            r.outputs.append(tokens[name])
            emitted.append([row, name, len(r.outputs), tokens[name]])
        return dict(
            evict=victims,
            spans=[[n, inputs[n]["past"], q] for n, q in jobs],
            take=take,
            score=scored,
            emit=emitted,
            evidence=evidence,
        )
