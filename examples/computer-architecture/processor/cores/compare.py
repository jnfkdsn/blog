"""Compare the boundary of each cycle, then line up optional hardware samples."""

from dataclasses import dataclass
from platform32 import State, Event, Access
from memory.port import Pins
from spec.reference import step
from cores.single import tick
from cores.multi import Multi


@dataclass(frozen=True)
class Row:
    cycle: int
    seq: int
    pc: int
    phase: str
    pins: Pins | None
    event: Event | None


@dataclass
class Run:
    state: State
    trace: list
    events: list
    status: str


def compare(image, waits=((0, 0),), fail=None, limit=10000, hardware=None):
    ref, single, cpu = State(image), State(image), Multi(image, waits, fail)
    trace, events, status = [], [], "limit"
    completed = None  # a successful response waiting for this instruction's W
    hw = iter(hardware) if hardware is not None else None
    for k in range(1, limit + 1):
        s = cpu.s
        seq, pc, phase = s.seq, s.pc, cpu.phase
        result = cpu.tick()
        row = Row(k, seq, pc, phase, cpu.pins, result)
        trace.append(row)

        def require(condition, label, actual=None):
            if not condition:
                raise AssertionError(
                    f"edge {k}, seq {seq}, PC {pc:#x}, {phase}: "
                    f"{label}, observed {actual!r}, model {row!r}"
                )

        # Each dynamic LW/SW has exactly one transfer. The port checks handshakes
        # within a transfer, but cannot tell two successive instructions apart.
        p = row.pins
        require((p is not None) == (phase == "M"), "port outside M or missing")
        if p:
            require(p.tx == ref.accesses, "transaction number", p.tx)
        if completed is not None:
            require(phase == "W" and result is not None, "missing W after response")
        if p and p.reply:
            if p.error:
                require(result is not None and result.status == "response", "lost failure")
            else:
                require(result is None, "early retirement on response")
                completed = Access("W" if p.write else "R", p.address, p.data if p.write else p.read)

        if result:
            require((result.status == "commit") == (phase == "W"), "wrong commit phase")
            if result.status == "response":
                require(p and p.reply and p.error, "failure without a response")
            require(result.access == completed, "response vs committed access", completed)
            completed = None
            expected = step(ref, fail)
            require(expected == result, "spec event", expected)
            short = tick(single, fail)
            require(short == expected, "single-cycle event", short)
            events.append(expected)
        # No architectural mutation even during stall cycles.
        for name, target in (("single", single), ("multi", s)):
            for attr in ("pc", "x", "mem", "seq", "accesses"):
                want, got = getattr(ref, attr), getattr(target, attr)
                if want != got:
                    if attr in ("x", "mem"):
                        i = next(i for i, v in enumerate(want) if got[i] != v)
                        require(False, f"{name} {attr}[{i:#x}] expected {want[i]:#x}", got[i])
                    require(False, f"{name} {attr} expected {want}", got)
        if hw is not None:
            sample = next(hw, None)
            require(sample is not None, "missing RTL edge")
            observed, pc_after, regs = sample
            require(observed == row, "RTL event or pins", observed)
            require(pc_after == ref.pc, "RTL next architectural PC", pc_after)
            require(regs == ref.x, "RTL register file", regs)
        if result and result.status != "commit":
            status = result.status
            require(cpu.bus.payload is None and not cpu.sent, "transaction still pending")
            break
    if hw is not None and next(hw, None) is not None:
        raise AssertionError("extra RTL edges")
    return Run(ref, trace, events, status)
