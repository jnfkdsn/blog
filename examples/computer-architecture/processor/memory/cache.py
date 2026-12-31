"""Word requests to a single data cache. No timing or coherence in this file."""

from dataclasses import dataclass
from platform32 import RAM


@dataclass(frozen=True)
class Layout:
    sets: int = 4
    ways: int = 1
    size: int = 16  # bytes per line
    replacement: str = "lru"
    write: str = "back"
    allocate: bool = True

    def __post_init__(self):
        # Every fill must stay inside one mapped 4 KiB region.
        if any(type(n) is not int or n < 1 for n in (self.sets, self.ways, self.size)):
            raise ValueError("positive set, way and byte counts required")
        if self.size % 4 or 4096 % self.size:
            raise ValueError("a line must contain whole words and divide a page")
        if self.replacement not in ("lru", "fifo") or self.write not in ("back", "through"):
            raise ValueError("use lru/fifo and back/through")
        if type(self.allocate) is not bool:
            raise ValueError("allocate must be bool")

    def split(self, address):
        q, offset = divmod(address, self.size)
        tag, index = divmod(q, self.sets)
        return tag, index, offset

    def base(self, tag, index):
        return (tag * self.sets + index) * self.size


@dataclass
class Line:
    tag: int
    data: bytearray
    dirty: bool = False


@dataclass(frozen=True)
class Transfer:
    tx: int | None  # parent word transaction, None for final drain
    kind: str
    address: int
    size: int  # payload bytes; no headers
    cycle: int | None = None  # completion edge, if timed


@dataclass(frozen=True)
class Lookup:
    tx: int
    tag: int
    index: int
    offset: int
    hit: bool
    bypass: bool
    victim: int | None  # aligned byte address
    dirty: bool


def patch(data, start, value, mask):
    for i, byte in enumerate(value.to_bytes(4, "little")):
        if mask & (1 << i):
            data[start + i] = byte


class Cache:
    def __init__(self, initial, layout=Layout()):
        self.layout = layout
        self.lower = bytearray(initial)
        # Each list contains valid lines only. Replacement candidate first.
        self.groups = [[] for _ in range(layout.sets)]
        self.traffic = []

    def lookup(self, tx, a):
        if (
            a.kind not in ("R", "W")
            or a.address % 4
            or not any(lo <= a.address < hi <= len(self.lower) for lo, hi in RAM)
        ):
            raise ValueError("expected an aligned word in mapped RAM")
        if not (1 <= a.mask <= 15 and 0 <= a.value < 2**32) or a.kind == "R" and a.mask != 15:
            raise ValueError("bad word value or lane mask")
        cfg = self.layout
        tag, index, offset = cfg.split(a.address)
        group = self.groups[index]
        hit = any(line.tag == tag for line in group)
        bypass = not hit and a.kind == "W" and not cfg.allocate
        full = not hit and not bypass and len(group) == cfg.ways
        victim = cfg.base(group[0].tag, index) if full else None
        return Lookup(tx, tag, index, offset, hit, bypass, victim, full and group[0].dirty)

    def writeback(self, index, line, tx, cycle=None):
        base = self.layout.base(line.tag, index)
        self.lower[base : base + len(line.data)] = line.data
        self.traffic.append(Transfer(tx, "writeback", base, len(line.data), cycle))
        line.dirty = False

    def resolve(self, h, cycle=None):
        """Supply an old word or reserve the line. No new store data yet."""
        if h.bypass:
            return None
        cfg = self.layout
        group = self.groups[h.index]
        if h.hit:
            line = next(x for x in group if x.tag == h.tag)
            if cfg.replacement == "lru":
                group.remove(line)
                group.append(line)
        else:
            if len(group) == cfg.ways:
                if group[0].dirty:
                    raise AssertionError("dirty victim still owns the current bytes")
                group.pop(0)
            base = cfg.base(h.tag, h.index)
            line = Line(h.tag, self.lower[base : base + cfg.size])
            group.append(line)
            self.traffic.append(Transfer(h.tx, "fill", base, cfg.size, cycle))
        return int.from_bytes(line.data[h.offset : h.offset + 4], "little")

    def commit(self, h, a, cycle=None):
        if not h.bypass:
            line = next(x for x in self.groups[h.index] if x.tag == h.tag)
            patch(line.data, h.offset, a.value, a.mask)
            line.dirty = self.layout.write == "back"
        if h.bypass or self.layout.write == "through":
            patch(self.lower, a.address, a.value, a.mask)
            self.traffic.append(Transfer(h.tx, "write", a.address, a.mask.bit_count(), cycle))

    def access(self, tx, a):
        """One untimed access, with an already ordered store if applicable."""
        h = self.lookup(tx, a)
        if h.dirty:
            self.writeback(h.index, self.groups[h.index][0], tx)
        word = self.resolve(h)
        if a.kind == "W":
            self.commit(h, a)
            word = a.value
        return h, word

    def snapshot(self):
        """Logical memory at this boundary. Observation cannot fill or refresh a line."""
        view = self.lower.copy()
        for i, group in enumerate(self.groups):
            tags = {line.tag for line in group}
            if len(tags) != len(group) or len(group) > self.layout.ways:
                raise AssertionError("duplicate tag or overfull set")
            for line in group:
                base = self.layout.base(line.tag, i)
                if not line.dirty and line.data != self.lower[base : base + len(line.data)]:
                    raise AssertionError("clean copy differs from lower memory")
                view[base : base + len(line.data)] = line.data
        return view

    def drain(self):
        for i, group in enumerate(self.groups):
            for line in group:
                if line.dirty:
                    self.writeback(i, line, None)


def replay(initial, accesses, layout=Layout()):
    """Return (final cache, rows). Read values come from the model."""
    cache = Cache(initial, layout)
    seen, stack, rows = set(), [], []
    for tx, a in enumerate(accesses):
        h, word = cache.access(tx, a)
        q = a.address // layout.size
        distance = stack.index(q) if q in seen else None
        if h.hit:
            cause = "hit"
        elif q not in seen:
            cause = "cold"
        elif distance >= layout.sets * layout.ways:
            cause = "capacity"
        else:
            cause = "conflict"
        if layout.replacement != "lru" or not layout.allocate:
            cause = "hit" if h.hit else "miss"  # a policy change needs its own control
        rows.append((h, word, distance, cause))
        if q in seen:
            stack.remove(q)
        seen.add(q)
        stack.insert(0, q)
    return cache, rows
