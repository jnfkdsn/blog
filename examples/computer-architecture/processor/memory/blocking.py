"""Blocking, write-back, write-allocate port for the five-stage core."""

from dataclasses import dataclass
from cores.pipeline import Pipeline
from cores.pipe_check import check
from memory.cache import Cache, Layout
from memory.port import Pins
from platform32 import Access, State
from spec.reference import step


@dataclass(frozen=True)
class Timing:
    layout: Layout = Layout()
    fill: int = 6
    spill: int = 4

    def __post_init__(self):
        if self.layout.write != "back" or not self.layout.allocate:
            raise ValueError("the timed port implements write-back with allocation")
        if any(type(n) is not int or n < 1 for n in (self.fill, self.spill)):
            raise ValueError("positive lower-level service times required")


class Blocking:
    def __init__(self, initial, timing, fail):
        self.cache = Cache(initial, timing.layout)
        self.timing, self.fail = timing, fail
        self.tx = self.now = 0
        self.payload = self.reservation = None
        self.history = []

    def cycle(self, req, write, address, data, _unused_architectural_memory):
        # Look up at grant. Even if M waits, it cannot submit a second lookup.
        if self.reservation is not None:
            raise AssertionError("store still waiting for W")
        attempt = Access("W" if write else "R", address, data)
        if req:
            if self.payload is not None:
                raise AssertionError("duplicate acceptance")
            self.payload = attempt
            self.start = self.now
            self.h = self.cache.lookup(self.tx, attempt)
            self.failed = self.fail == (self.tx, address)
            self.history.append((self.start, self.h, self.failed))
        if self.payload != attempt:
            raise AssertionError("lost request or payload changed")
        h = self.h
        age = self.now - self.start
        spill = self.timing.spill if h.dirty else 0
        if h.dirty and age == spill:
            self.cache.writeback(h.index, self.cache.groups[h.index][0], h.tx, self.now)
        # Injected errors are detected at the grant, before replacement.
        reply = self.failed or h.hit or age == spill + self.timing.fill
        read = 0
        if reply:
            if not self.failed:
                old = self.cache.resolve(h, self.now)
                if write:
                    self.reservation = (h, attempt)
                else:
                    read = old
            self.payload = None
            self.tx += 1
        return Pins(h.tx, write, address, data, req, req, reply, self.failed, read)

    def publish(self, a):
        if self.reservation is None or a != self.reservation[1]:
            raise AssertionError("unreserved store")
        self.cache.commit(self.reservation[0], a, self.now)
        self.reservation = None


class Cached(Pipeline):
    def __init__(self, image, timing, fail, one_port):
        super().__init__(image, one_port=one_port)
        self.bus = Blocking(image.initial, timing, fail)

    def commit(self, w):
        ev = super().commit(w)
        if ev and ev.access and ev.access.kind == "W":
            self.bus.publish(ev.access)
        return ev

    def tick(self):
        self.bus.now = self.cycle + 1
        row = super().tick()
        # s.mem is the architectural monitor. No load or refill uses it.
        if self.bus.cache.snapshot() != self.s.mem:
            raise AssertionError("cache projection differs from committed bytes")
        return row


def oracle(image, timing, fail, limit):
    """Independent tag-only prediction from the ISA. Never sent to the cache."""
    ref = State(image)
    cfg = timing.layout
    sets = [[] for _ in range(cfg.sets)]  # full block numbers, MRU first
    dirty = set()
    expected, delays = [], []
    for _ in range(limit):
        ev = step(ref, fail)
        if ev.status == "response":
            delays.append((0, 0))
        if ev.status != "commit":
            break
        a = ev.access
        if a is None:
            continue
        q = a.address // cfg.size
        group = sets[q % cfg.sets]
        delay = 0
        if q not in group:
            if len(group) == cfg.ways:
                victim = group.pop()
                if victim in dirty:
                    dirty.remove(victim)
                    delay += timing.spill
                    expected.append((len(delays), "writeback", victim * cfg.size, delay))
            delay += timing.fill
            expected.append((len(delays), "fill", q * cfg.size, delay))
            group.insert(0, q)
        elif cfg.replacement == "lru":
            group.remove(q)
            group.insert(0, q)
        if a.kind == "W":
            dirty.add(q)
        delays.append((0, delay))
    return delays or [(0, 0)], expected


def simulate(image, timing=Timing(), fail=None, limit=20000, one_port=False, core=Cached):
    delays, expected = oracle(image, timing, fail, limit)
    machines = []

    def construct(program, _unused_delays, failure, shared):
        cpu = core(program, timing, failure, shared)
        machines.append(cpu)
        return cpu

    run = check(image, delays, fail, limit, one_port, construct)
    bus = machines[0].bus
    grants = {r.pins.tx: r.cycle for r in run.trace if r.pins and r.pins.grant}
    want = [
        (tx, kind, addr, grants[tx] + dt)
        for tx, kind, addr, dt in expected
        if tx in grants and grants[tx] + dt <= len(run.trace)
    ]
    actual = [(t.tx, t.kind, t.address, t.cycle) for t in bus.cache.traffic]
    if actual != want:
        raise AssertionError(f"lower transactions: {actual} vs {want}")
    if run.status != "limit" and (bus.reservation or bus.payload):
        raise AssertionError("live word on exit")
    return run, bus
