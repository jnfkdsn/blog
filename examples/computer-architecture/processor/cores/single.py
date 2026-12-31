"""Independent instruction and data reads. One call = one clock edge."""

from platform32 import END, MASK, Event, Access
from cores.parts import decode, alu, address_fault, retire


def tick(s, fail=None):
    pc = s.pc
    w = s.code.get(pc)
    if pc == END:
        return Event(s.seq, pc, None, "end")
    if w is None:
        return Event(s.seq, pc, None, "fetch", bad=pc)
    c = decode(w)
    if c is None:
        return Event(s.seq, pc, w, "outside_subset")

    # All read ports see the pre-edge snapshot, even if dest == src1.
    a, b = s.x[c.src1], s.x[c.src2]
    operand = b if c.op in ("add", "sub", "slt", "beq", "bne") else c.imm
    y = alu(a, operand, "sub" if c.branch else c.op)
    fall, relative = pc + 4, (pc + c.imm) & MASK
    taken = c.branch and ((y == 0) == (c.op == "beq"))
    nxt = relative if taken or c.op == "jal" else fall
    if c.op == "jalr":
        nxt = y & ~1
    if nxt & 3:
        return Event(s.seq, pc, w, "target_align", bad=nxt)
    val, access = (fall if c.link else y), None
    if c.memory:
        fault = address_fault(y)
        if fault or fail == (s.accesses, y):
            return Event(s.seq, pc, w, fault or "response", bad=y)
        if c.op == "lw":
            val = int.from_bytes(s.mem[y : y + 4], "little")
            access = Access("R", y, val)
        else:
            access = Access("W", y, b)
    return retire(s, w, c, nxt, val, access)
