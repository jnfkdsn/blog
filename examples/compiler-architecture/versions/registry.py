"""One transition at a time. Integers and immutable records, no native compiler."""
from dataclasses import dataclass


@dataclass(frozen=True)
class Model:
    generation: int
    w: int
    bias: int


@dataclass(frozen=True)
class Code:
    number: int
    frozen: Model | None  # None means late binding


@dataclass(frozen=True)
class Use:
    code: Code
    model: Model

    @property
    def parameters(self):
        return self.model if self.code.frozen is None else self.code.frozen

    def start(self, x):
        return x * self.parameters.w

    def finish(self, product):
        return product + self.parameters.bias


class Registry:
    """One fixed shape. Each method models a single atomic transition."""
    def __init__(self, frozen, budget=2):
        self.frozen = frozen
        self.model = Model(7,2,1)
        self.base = Code(0,None)
        self.limit = budget
        self.count = 0
        self.ready = {}
        self.jobs = {}

    @property
    def key(self):
        return self.model if self.frozen else None

    def acquire(self):
        key = self.key
        if key in self.ready:
            return Use(self.ready[key], self.model), "hit"
        reason = "pending" if key in self.jobs else "budget"
        if key not in self.jobs and self.count < self.limit:
            self.count += 1
            self.jobs[key] = Code(self.count, key)
            reason = "build"
        return Use(self.base, self.model), reason

    def complete(self, job, valid=True):
        # A cancelled job can report back after a new job has reserved its key.
        if self.jobs.get(job.frozen) is not job:
            return "obsolete"
        del self.jobs[job.frozen]
        if not valid:
            return "invalid"
        self.ready[job.frozen] = job
        return "publish"

    def retire(self):
        self.ready.pop(self.key, None)
        self.jobs.pop(self.key, None)

    def update(self, model):
        if model.generation <= self.model.generation:
            raise ValueError("non-monotone generation")
        if self.frozen:
            self.retire()
        self.model = model


def replay(frozen):
    r = Registry(frozen)
    a, first = r.acquire()
    job = r.jobs[r.key]
    c = a.start(1)
    r.update(Model(8,4,10))
    b, next_request = r.acquire()
    state = r.complete(job)
    if frozen:
        assert state == "obsolete"
        published = r.complete(r.jobs[r.key])
        assert published == "publish"
    d, hit = r.acquire()
    r.retire()
    print("frozen" if frozen else "late", first, next_request, state, hit,
          "code", d.code.number, "builds", r.count)
    print("old", a.finish(c), "mixed", c+r.model.bias,
          "new", b.finish(b.start(1)), "held", d.finish(d.start(1)))


def bias_only(frozen):
    """Compare normal dispatch with forcing the very same old entry."""
    r = Registry(frozen)
    r.acquire()
    r.complete(r.jobs[r.key])
    old, _ = r.acquire()  # the specialized version is ready before the update
    r.update(Model(8, 2, 6))
    current, reason = r.acquire()
    forced = Use(old.code, r.model)  # bypass key lookup for this comparison only
    return reason, current.finish(current.start(1)), forced.finish(forced.start(1))


if __name__ == "__main__":
    replay(False)
    replay(True)
    for frozen in (False, True):
        reason, normal, forced = bias_only(frozen)
        print("bias only", "frozen" if frozen else "late", reason,
              "normal", normal, "force old code", forced)
