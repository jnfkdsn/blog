"""No instruction overlap. PC stays at the current instruction until W."""

from platform32 import State, END, Event, Access
from cores.parts import decode, alu, address_fault, retire
from memory.port import Port


class Multi:
    def __init__(self, image, waits, fail):
        self.s = State(image)
        self.bus = Port(waits, fail)
        self.phase = "F"
        self.pins = None
        self.sent = False

    def tick(self):
        s = self.s
        self.pins = None
        if self.phase == "F":
            if s.pc == END:
                return Event(s.seq, s.pc, None, "end")
            if s.pc not in s.code:
                return Event(s.seq, s.pc, None, "fetch", bad=s.pc)
            self.ir = s.code[s.pc]
            self.phase = "D"

        elif self.phase == "D":
            c = decode(self.ir)
            if not c:
                return Event(s.seq, s.pc, self.ir, "outside_subset")
            self.control = c
            self.a, self.b = s.x[c.src1], s.x[c.src2]
            self.nxt = alu(s.pc, 4)
            self.phase = "X"

        elif self.phase == "X":
            c = self.control
            # One word ALU, plus a separate equality test for the branch.
            lhs = s.pc if c.op == "jal" or c.branch else self.a
            rhs = self.b if c.op in ("add", "sub", "slt") else c.imm
            y = alu(lhs, rhs, c.op)
            self.value = self.nxt if c.link else y
            if c.link or (c.branch and ((self.a == self.b) == (c.op == "beq"))):
                self.nxt = y & ~1 if c.op == "jalr" else y
                if self.nxt & 3:
                    return Event(s.seq, s.pc, self.ir, "target_align", bad=self.nxt)
            if c.memory:
                fault = address_fault(y)
                if fault:
                    return Event(s.seq, s.pc, self.ir, fault, bad=y)
                self.address = y
                self.sent = False
                self.phase = "M"
            else:
                self.phase = "W"

        elif self.phase == "M":
            store = self.control.op == "sw"
            p = self.bus.cycle(not self.sent, store, self.address, self.b if store else 0, s.mem)
            self.pins = p
            accept = p.req and p.grant
            if p.reply and (self.sent or accept):
                self.sent = False
                if p.error:
                    return Event(s.seq, s.pc, self.ir, "response", bad=self.address)
                if not store:
                    self.value = p.read
                self.phase = "W"
            else:
                self.sent |= accept

        else:  # W is the only edge allowed to change the architectural state.
            access = None
            if self.control.op == "lw":
                access = Access("R", self.address, self.value)
            if self.control.op == "sw":
                access = Access("W", self.address, self.b)
            self.phase = "F"
            return retire(s, self.ir, self.control, self.nxt, self.value, access)
