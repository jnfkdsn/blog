"""Instruction-at-a-time specification. The clocked models do not import its decode."""

from platform32 import END, MASK, RAM, Access, Event


def supported(w):
    return (
        (w & 0xFE00707F) in (0x33, 0x40000033, 0x2033)
        or (w & 0x707F) in (0x13, 0x2003, 0x2023, 0x63, 0x1063, 0x67)
        or (w & 127) == 0x6F
    )


def sext(n, width):
    return n - (1 << width) if n >= 1 << (width - 1) else n


def step(s, fail=None):
    """A fault never performs even a partial update. Access numbers start at zero."""
    pc = s.pc
    w = s.code.get(pc)

    def stop(cause, address=None):
        return Event(s.seq, pc, w, cause, bad=address)

    if pc == END:
        return stop("end")
    if w is None:
        return stop("fetch", pc)
    if not supported(w):
        return stop("outside_subset")

    a, b = s.x[(w >> 15) & 31], s.x[(w >> 20) & 31]
    op, d = w & 127, (w >> 7) & 31
    i = sext(w >> 20, 12)
    pc1, val, data = pc + 4, None, None
    if op == 0x33:
        if w & 0x2000:
            val = int(sext(a, 32) < sext(b, 32))
        else:
            val = a - b if w >> 30 else a + b
    elif op == 0x13:
        val = a + i
    elif op in (3, 35):
        offset = i if op == 3 else sext(((w >> 25) << 5) + d, 12)
        addr = (a + offset) & MASK
        if addr % 4:
            return stop("data_align", addr)
        if not any(lo <= addr and addr + 4 <= hi for lo, hi in RAM):
            return stop("data_range", addr)
        if fail == (s.accesses, addr):
            return stop("response", addr)
        if op == 3:
            val = int.from_bytes(s.mem[addr : addr + 4], "little")
            data = Access("R", addr, val)
        else:
            data = Access("W", addr, b)
    elif op == 0x63:
        if (a != b) == bool(w & 4096):
            # Immediate weights contributed by each group of source bits.
            pc1 = (
                pc
                + 2 * ((w >> 8) & 15)
                + 32 * ((w >> 25) & 63)
                + 2048 * ((w >> 7) & 1)
                - 4096 * (w >> 31)
            )
    elif op == 0x6F:
        val = pc + 4
        pc1 = (
            pc
            + 2 * ((w >> 21) & 1023)
            + 2048 * ((w >> 20) & 1)
            + (w & 0xFF000)
            - (w >> 31) * 1048576
        )
    else:  # only JALR remains
        val = pc + 4
        pc1 = (a + i) & ~1

    pc1 &= MASK
    if pc1 % 4:
        return stop("target_align", pc1)
    reg = (d, val & MASK) if d and val is not None else None
    event = Event(s.seq, pc, w, "commit", pc1, reg, data)
    if reg:
        s.x[d] = reg[1]
    if data:
        s.accesses += 1
        if data.kind == "W":
            s.mem[addr : addr + 4] = b.to_bytes(4, "little")
    s.pc = pc1
    s.seq += 1
    return event
