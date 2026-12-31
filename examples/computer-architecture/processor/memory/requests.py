"""Read-only timing experiment. A block number denotes an entire line.
No instruction engine here. Each distinct line stays resident after its first fill.
"""

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Request:
    line: int
    after: tuple = ()  # earlier request IDs, zero-based
    release: int = 0


@dataclass(frozen=True)
class Service:
    entries: int = 4
    targets: int = 4
    latency: int = 40  # admission through last byte, without queuing
    burst: int = 4
    channels: int = 1
    banks: int = 0  # 0 selects the fixed preparation time
    columns: int = 2  # complete lines per DRAM row
    pre: int = 3
    act: int = 4
    col: int = 2

    def __post_init__(self):
        if any(type(x) is not int or x < 1 for k, x in vars(self).items() if k != "banks"):
            raise ValueError("positive integer timing and resource counts required")
        if type(self.banks) is not int or self.banks < 0:
            raise ValueError("banks must be nonnegative")
        if not self.banks and self.latency <= self.burst:
            raise ValueError("fixed latency must include preparation and burst")


@dataclass
class Miss:
    line: int
    channel: int
    bank: int | None
    row: int | None
    path: str
    enter: int
    start: int
    ready: int  # first tick eligible to use the return channel
    targets: list = field(default_factory=list)
    send: int | None = None
    done: int | None = None


@dataclass
class Visit:
    ready: int | None = None
    admit: int | None = None
    kind: str = ""
    done: int | None = None
    stalls: dict = field(default_factory=dict)


def prepare(line, now, cfg, state):
    word, ch = divmod(line, cfg.channels)
    if not cfg.banks:
        return Miss(line, ch, None, None, "fixed", now, now, now + cfg.latency - cfg.burst)
    section, bank = divmod(word, cfg.banks)
    row = section // cfg.columns
    # Reserve this bank in FIFO order. state contains its *last scheduled* row.
    free, previous = state.get((ch, bank), (0, None))
    start = max(now, free)
    path = "closed" if previous is None else "hit" if previous == row else "conflict"
    ready = start + {"closed": cfg.act, "hit": 0, "conflict": cfg.pre + cfg.act}[path] + cfg.col
    state[ch, bank] = ready, row
    return Miss(line, ch, bank, row, path, now, start, ready)


def issue(requests, cfg=Service(), *, limit=100000):
    """One lookup per tick, lowest ready ID first. Return before reallocation."""
    requests = list(requests)
    for i, r in enumerate(requests):
        if any(type(n) is not int or n < 0 for n in (r.line, r.release)) or not isinstance(
            r.after, tuple
        ):
            raise ValueError("nonnegative line and release, tuple of predecessors required")
        if any(type(p) is not int or not 0 <= p < i for p in r.after):
            raise ValueError("predecessors must be earlier request IDs")
    visits = [Visit() for _ in requests]
    todo = list(range(len(visits)))
    fills, active, state, free, resident = [], {}, {}, {}, set()
    for now in range(limit + 1):
        # Each channel has its own bus. The entire line becomes valid at done.
        for q, m in list(active.items()):
            if m.done == now:
                for i in m.targets:
                    visits[i].done = now
                resident.add(q)
                del active[q]
        if not todo and not active and all(v.done <= now for v in visits):
            return visits, fills

        # Prepared data can wait in a buffer owned by its entry.
        for m in sorted(active.values(), key=lambda x: (x.ready, x.enter)):
            if m.send is None and m.ready <= now and free.get(m.channel, 0) <= now:
                m.send = now
                free[m.channel] = m.done = now + cfg.burst

        ready = []
        for i in todo:
            r = requests[i]
            if r.release <= now and all(
                visits[p].done is not None and visits[p].done <= now for p in r.after
            ):
                if visits[i].ready is None:
                    visits[i].ready = now
                ready.append(i)
        if not ready:
            continue
        # Lowest ID wins. A refused request is retried; no second lookup this tick.
        i = ready[0]
        v, q = visits[i], requests[i].line
        if q in resident:
            v.kind, v.done = "hit", now + 1
        elif q in active:
            if len(active[q].targets) >= cfg.targets:
                v.stalls["targets"] = v.stalls.get("targets", 0) + 1
                continue
            active[q].targets.append(i)
            v.kind = "merge"
        else:
            if len(active) >= cfg.entries:
                v.stalls["entries"] = v.stalls.get("entries", 0) + 1
                continue
            m = prepare(q, now, cfg, state)
            m.targets.append(i)
            active[q] = m
            fills.append(m)
            v.kind = "new"
        v.admit = now
        todo.remove(i)
    raise TimeoutError("request stream has not drained within the observation window")
