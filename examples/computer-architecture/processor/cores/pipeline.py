"""One edge of an in-order teaching pipeline. Slots are immutable old-state values."""

from dataclasses import dataclass, replace

from cores.parts import Control, address_fault, alu, decode, retire
from memory.port import Pins, Port
from platform32 import Access, END, Event, MASK, State


@dataclass(frozen=True)
class Slot:
    fid: int
    pc: int
    word: int | None = None
    stop: str | None = None
    bad: int | None = None
    c: Control | None = None
    nxt: int | None = None
    value: int = 0  # register result or SW payload
    addr: int | None = None
    sent: bool = False
    access: Access | None = None  # response saved for W


@dataclass(frozen=True)
class Source:
    reg: int
    value: int
    via: str
    owner: int | None = None


@dataclass(frozen=True)
class Row:
    cycle: int
    slots: tuple  # F D X M W; None is invalid
    pcs: tuple
    sources: tuple  # X inputs before the edge, even during a hold
    target: int | None  # X request, before arbitration
    action: str
    hold: tuple  # IDs retained in place
    kill: tuple  # IDs discarded at this edge
    pins: Pins | None  # owned by M
    event: Event | None  # owned by W


def sources(c):
    """Actual integer-register reads, in operand order."""
    if c.op == "jal":
        return ()
    if c.op in ("addi", "lw", "jalr"):
        return (c.src1,)
    return (c.src1, c.src2)


def writer(t):
    return t.c.dest if t and not t.stop and t.c.write else 0


def operand(reg, registers, m, w):
    if reg == 0:
        return Source(0, 0, "zero")
    for stage, t in (("M", m), ("W", w)):
        if writer(t) == reg:
            if stage == "M" and t.c.op == "lw":
                raise AssertionError(f"x{reg} needs pending load #{t.fid}")
            return Source(reg, t.value, stage, t.fid)
    return Source(reg, registers[reg], "RF")


def interlock(x, d):
    return bool(writer(x) and x.c.op == "lw" and d and not d.stop and x.c.dest in sources(d.c))


def execute(t, inputs):
    """Candidate result after X, and a proposed redirect, if any."""
    if not t or t.stop:
        return t, None
    c = t.c
    a, b = ([src.value for src in inputs] + [0, 0])[:2]
    link = (t.pc + 4) & MASK
    take = c.link or (c.branch and ((a == b) == (c.op == "beq")))
    target = None
    if take:
        if c.op == "jalr":
            target = ((a + c.imm) & MASK) & ~1
        else:
            target = (t.pc + c.imm) & MASK
        if target & 3:
            return replace(t, stop="target_align", bad=target), None

    if c.memory:
        addr = (a + c.imm) & MASK
        fault = address_fault(addr)
        if fault:
            return replace(t, stop=fault, bad=addr), None
        return replace(t, nxt=link, addr=addr, value=b), None

    result = link if c.link else alu(a, c.imm if c.op == "addi" else b, c.op)
    return replace(t, nxt=link if target is None else target, value=result), target


def ids(*slots):
    return tuple(t.fid for t in slots if t)


class Pipeline:
    def __init__(self, image, waits=((0, 0),), fail=None, one_port=False):
        self.s = State(image)
        self.bus = Port(waits, fail)
        self.one_port = one_port
        self.cycle = self.serial = 0
        self.slots = self.offer(self.s.pc), None, None, None, None

    def offer(self, pc):
        # An F slot reserves an identity and an address. No instruction bytes yet.
        self.serial += 1
        return Slot(self.serial, pc)

    def fetch(self, f):
        if f.pc == END:
            return replace(f, stop="end")
        word = self.s.code.get(f.pc)
        if word is None:
            return replace(f, stop="fetch", bad=f.pc)
        return replace(f, word=word)

    def decode_slot(self, d):
        if not d or d.stop:
            return d
        control = decode(d.word)
        return replace(d, c=control, stop=None if control else "outside_subset")

    def memory(self, m, write_busy):
        """M slot after this edge, sampled pins, reason to block X (or None)."""
        if not m or m.stop or not m.c.memory:
            return m, None, None
        if write_busy:
            return m, None, "store-port"
        store = m.c.op == "sw"
        p = self.bus.cycle(not m.sent, store, m.addr, m.value, self.s.mem)
        accepted = m.sent or (p.req and p.grant)
        if not (p.reply and accepted):
            return replace(m, sent=accepted), p, "reply" if accepted else "grant"
        if p.error:
            return replace(m, stop="response", bad=m.addr, sent=False), p, None
        access = Access("W" if store else "R", m.addr, m.value if store else p.read)
        return replace(m, access=access, value=access.value, sent=False), p, None

    def commit(self, w):
        if not w:
            return None
        if w.pc != self.s.pc:
            raise AssertionError(f"W #{w.fid}: expected PC {self.s.pc:#x}, got {w.pc:#x}")
        if w.stop:
            return Event(self.s.seq, w.pc, w.word, w.stop, bad=w.bad)
        return retire(self.s, w.word, w.c, w.nxt, w.value, w.access)

    def tick(self):
        self.cycle += 1
        f, d, x, m, w = self.slots
        pins = target = None
        inputs = hold = kill = ()
        if w and w.stop:
            new = (None,) * 5
            action, kill = "terminal", ids(f, d, x, m)
        else:
            write_busy = bool(w and w.access and w.access.kind == "W")
            after_m, pins, block = self.memory(m, write_busy)
            if x and not x.stop:
                inputs = tuple(operand(r, self.s.x, m, w) for r in sources(x.c))
            after_x, target = execute(x, inputs)
            after_d = self.decode_slot(d)

            # Each tuple specifies the five simultaneous register inputs.
            if after_m and after_m.stop:
                action, kill = "M-stop", ids(f, d, x)
                new = None, None, None, None, after_m
            elif block:
                action, hold = block, ids(f, d, x, m)
                new = f, d, x, after_m, None
            elif after_x and after_x.stop:
                action, kill = "X-stop", ids(f, d)
                new = None, None, None, after_x, after_m
            elif target is not None:
                action, kill = "redirect", ids(f, d)
                new = self.offer(target), None, None, after_x, after_m
            elif interlock(x, after_d):
                action, hold = "load-use", ids(f, d)
                new = f, d, None, after_x, after_m
            elif after_d and after_d.stop:
                action, kill = "D-stop", ids(f)
                new = None, None, after_d, after_x, after_m
            elif self.one_port and f and (write_busy or pins):
                action, hold = "fetch-port", ids(f)
                new = f, None, after_d, after_x, after_m
            else:
                arriving = self.fetch(f) if f else None
                advance = arriving and not arriving.stop
                action = "advance" if advance else "F-stop" if arriving else "drain"
                new = (
                    self.offer(f.pc + 4) if advance else None,
                    arriving,
                    after_d,
                    after_x,
                    after_m,
                )

        # Only now may the architectural state change. X saw the old RF and W bus.
        event = self.commit(w)
        row = Row(
            self.cycle,
            tuple(t.fid if t else None for t in self.slots),
            tuple(t.pc if t else None for t in self.slots),
            inputs,
            target,
            action,
            hold,
            kill,
            pins,
            event,
        )
        self.slots = new
        return row
