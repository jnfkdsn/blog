"""Split the teaching engine at issue, device completion and host retirement.

Single host owner. One unfinished draft per request, many per engine. The
backend sends a completion only after its last physical access. No eviction.
"""
from dataclasses import dataclass
from .pages import Pool, Table
from .rows import plan_rows


@dataclass(frozen=True)
class Job:
    owner: tuple[str, int]
    start: int
    ids: tuple[int, ...]
    draft: Table


@dataclass(frozen=True)
class Batch:
    number: int
    jobs: tuple[Job, ...]


@dataclass(frozen=True)
class Source:
    owner: tuple[str, int]
    position: int
    producer: int
    row: int


def preview(batch, order):
    """Prepare a one-token continuation. Nothing here reserves space."""
    rows, offset = {}, 0
    for j in batch.jobs:
        offset += len(j.ids)
        rows[j.owner] = Source(j.owner, j.draft.length, batch.number, offset - 1)
    if len(set(order)) != len(order):
        raise ValueError("duplicate owner")
    return tuple(rows[k] for k in order)


class Window:
    def __init__(self, pages, width):
        self.pool = Pool(pages, width)
        self.live = {}
        self.serial = self.number = 0
        self.pending = {}

    def open(self, name):
        if name in self.live:
            raise ValueError("name still active")
        self.serial += 1
        owner = name, self.serial
        self.live[name] = owner
        self.pool.open(owner)
        return owner

    def active(self, owner):
        return self.live.get(owner[0]) == owner

    def cancel(self, owner):
        if not self.active(owner):
            return False
        del self.live[owner[0]]
        if owner not in self.pool.pending:
            self.pool.drop(owner)
        return True

    def issue(self, items):
        items = [(k, tuple(ids)) for k, ids in items]
        if not items or len({k for k, _ in items}) != len(items):
            raise ValueError("empty batch or duplicate owner")
        jobs = []
        try:
            for k, ids in items:
                if not self.active(k):
                    raise ValueError("stale owner")
                start = self.pool.current(k).length
                draft = self.pool.reserve(k, len(ids), None)
                jobs.append(Job(k, start, ids, draft))
        except Exception:
            # Atomic admission: no device call has been made.
            for j in jobs:
                self.pool.finish(j.owner, j.draft, abort=True)
            raise
        self.number += 1
        batch = Batch(self.number, tuple(jobs))
        self.pending[batch.number] = batch
        return batch

    def retire(self, batch, last_rows):
        """Consume a trusted completion once. Rows are before output compaction."""
        if self.pending.get(batch.number) is not batch:
            raise ValueError("unknown or duplicate callback")
        sources = preview(batch, [j.owner for j in batch.jobs])
        if set(last_rows) != {s.row for s in sources}:
            raise ValueError("missing or extra result")
        del self.pending[batch.number]
        accepted = {}
        for j, s in zip(batch.jobs, sources, strict=True):
            keep = self.active(j.owner)
            self.pool.finish(j.owner, j.draft, abort=not keep)
            if keep:
                accepted[s] = last_rows[s.row]
            else:
                self.pool.drop(j.owner)
        return accepted

    def resolve(self, routes, accepted):
        """Empty or invalidated rows are omitted, a stale live route is an error."""
        items = []
        for s in routes:
            if not self.active(s.owner):
                continue
            if self.pool.current(s.owner).length != s.position:
                raise ValueError("wrong prefix length")
            items.append((s.owner, [accepted[s]]))
        return items


class MiniPages:
    """Actual two-layer KV slots. The controller decides when to publish."""
    def __init__(self, model, pool):
        self.model, self.pool, self.memory = model, pool, {}

    def copy(self, src, dst, count):
        for i in range(count):
            self.memory[dst, i] = self.memory[src, i]  # immutable tuple of KV slices

    def history(self, table, end):
        import torch
        rows = [self.memory[table.locate(i, self.pool.width)] for i in range(end)]
        return [tuple(torch.cat(parts, dim=2) for parts in zip(*layer, strict=True))
                for layer in zip(*rows, strict=True)]

    def execute(self, batch):
        import torch
        from .mini import packed
        inputs = {j.owner:dict(past=j.start, input=list(j.ids), next=True, score=[])
                  for j in batch.jobs}
        plan = plan_rows(list(inputs), inputs)
        past = {j.owner:self.history(j.draft, j.start) for j in batch.jobs if j.start}
        with torch.no_grad():
            scores, updated = packed(self.model, plan, past)
        if not torch.isfinite(scores).all():
            raise ArithmeticError("nonfinite scores")
        for j in batch.jobs:
            for i in range(j.start, j.draft.length):
                self.memory[j.draft.locate(i, self.pool.width)] = tuple(
                    tuple(x[:, :, i:i+1].clone() for x in pair) for pair in updated[j.owner])
        return {r:int(scores[r].argmax()) for r in plan["next"].values()}, scores
