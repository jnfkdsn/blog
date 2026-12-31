"""Field wiring, control decode, ALU and the architectural write ports."""

from dataclasses import dataclass
from platform32 import MASK, Event


@dataclass(frozen=True)
class Control:
    op: str
    dest: int
    src1: int
    src2: int
    imm: int
    write: bool
    memory: bool
    branch: bool
    link: bool


def decode(w):
    def extend(bits, n):
        sign = 1 << (n - 1)
        return ((bits ^ sign) - sign) & MASK

    opcode, f3, f7 = w & 127, (w >> 12) & 7, w >> 25
    d, a, b = (w >> 7) & 31, (w >> 15) & 31, (w >> 20) & 31
    imm = extend(w >> 20, 12)
    if opcode == 51:
        op = {(0, 0): "add", (32, 0): "sub", (0, 2): "slt"}.get((f7, f3))
    elif opcode == 35 and f3 == 2:
        op, imm = "sw", extend((f7 << 5) | d, 12)
    elif opcode == 99 and f3 in (0, 1):
        op = "bne" if f3 else "beq"
        imm = extend(((w >> 31) << 12) | ((d & 1) << 11) | ((f7 & 63) << 5) | (d & 30), 13)
    elif opcode == 111:
        op = "jal"
        imm = extend(
            ((w >> 31) << 20) | (w & 0xFF000) | (((w >> 20) & 1) << 11) | ((w >> 20) & 2046), 21
        )
    else:
        op = {(19, 0): "addi", (3, 2): "lw", (103, 0): "jalr"}.get((opcode, f3))
    if not op:
        return None
    return Control(
        op,
        d,
        a,
        b,
        imm,
        op not in ("sw", "beq", "bne"),
        op in ("lw", "sw"),
        op in ("beq", "bne"),
        op in ("jal", "jalr"),
    )


def alu(a, b, op="add"):
    sub = op in ("sub", "slt")
    y = (a + (b ^ (MASK if sub else 0)) + sub) & MASK
    if op == "slt":
        overflow = (a ^ b) & (a ^ y)
        return (y ^ overflow) >> 31
    return y


def address_fault(addr):
    if addr & 3:
        return "data_align"
    if addr >> 12 not in (2, 8):
        return "data_range"
    return None


def retire(s, word, control, nxt, value, access=None):
    reg = (control.dest, value) if control.write and control.dest else None
    effect = Event(s.seq, s.pc, word, "commit", nxt, reg, access)
    if reg:
        s.x[reg[0]] = reg[1]
    if access:
        s.accesses += 1
        if access.kind == "W":
            a = access.address
            s.mem[a : a + 4] = access.value.to_bytes(4, "little")
    s.pc = nxt
    s.seq += 1
    return effect
