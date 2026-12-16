"""22–23. Emit GNU assembly for the integer subset of Linux x86-64 System V."""
from dataclasses import dataclass
import re

from toycc.backend.x86.allocate import PRESERVED
from toycc.backend.x86.machine import serialize

ARG = ("%rdi", "%rsi", "%rdx", "%rcx", "%r8", "%r9")
LOW = {"%rax": "%eax", "%rbx": "%ebx", "%rdi": "%edi", "%rsi": "%esi",
       "%rdx": "%edx", "%rcx": "%ecx", **{f"%r{i}": f"%r{i}d" for i in range(8, 16)}}


@dataclass
class Frame:
    saved: list
    slots: int
    pad: int

    @property
    def space(self):
        return self.slots * 8 + self.pad

    def location(self, home):
        if isinstance(home, int):
            return f"-{8 * (len(self.saved) + home + 1)}(%rbp)"
        return home


def frame_for(home):
    saved = [r for r in PRESERVED if r in home.values()]
    slots = max((p + 1 for p in home.values() if isinstance(p, int)), default=0)
    pad = (-8 * (len(saved) + slots)) % 16
    return Frame(saved, slots, pad)


def symbol(name):
    if not re.fullmatch(r"[A-Za-z_][A-Za-z_0-9]*", name):
        raise ValueError("native symbols require ASCII source names")
    return "toy_fn_" + name


def emit(name, machine, home):
    sym = symbol(name)
    frame = frame_for(home)
    lines = [f".globl {sym}", f".type {sym}, @function", sym + ":"]
    errors = set()

    def label(b):
        return ".L." + name + "." + b

    def put(text):
        lines.append("    " + text)

    def loc(v):
        return frame.location(home[v]) if isinstance(v, str) else "$" + str(int(v))

    def low(x):
        return LOW.get(x, x)

    def move(dst, src):
        # All homes are 8 bytes. Only the low 32 bits of scalars are significant.
        if dst == src:
            return
        if "(" in src and "(" in dst:
            put(f"movq {src}, %rax")
            src = "%rax"
        put(f"movq {src}, {dst}")

    def arith(op, dest, x, y):
        # Reads may share a location with the result. Finish both before writeback.
        put(f"movl {low(loc(x))}, %eax")
        opcode = {"add": "addl", "sub": "subl", "mul": "imull"}[op]
        put(f"{opcode} {low(loc(y))}, %eax")
        put("jo " + label("overflow"))
        errors.add("overflow")
        move(loc(dest), "%rax")

    put("pushq %rbp")
    put("movq %rsp, %rbp")
    for r in frame.saved:
        put(f"pushq {r}")
    if frame.space:
        put(f"subq ${frame.space}, %rsp")
    for v, r in zip(machine.params, ARG):
        move(loc(v), r)
    for b, code in machine.layout():
        lines.append(label(b) + ":")
        for op, *a in code:
            if op in ("add", "sub", "mul"):
                arith(op, *a)
            elif op in ("jl", "lt"):
                x, y = a[:2] if op == "jl" else a[1:]
                put(f"movl {low(loc(x))}, %eax")
                put(f"cmpl {low(loc(y))}, %eax")
                if op == "jl":
                    put("jl " + label(a[2]))
                    put("jmp " + label(a[3]))
                else:
                    put("setl %al")
                    put("movzbl %al, %eax")
                    move(loc(a[0]), "%rax")
            elif op == "br":
                put(f"movl {low(loc(a[0]))}, %eax")
                put("testl %eax, %eax")
                put("jne " + label(a[1]))
                put("jmp " + label(a[2]))
            elif op == "jump":
                put("jmp " + label(a[0]))
            elif op == "parallel":
                pairs = [(loc(d), loc(s)) for d, s in a]
                for d, s in serialize(pairs, "%r11"):
                    move(d, s)
            elif op == "addr":
                d, base, length, index = a
                # Unsigned comparison also rejects negatives for length <= INT32_MAX.
                put(f"movl {low(loc(index))}, %eax")
                put(f"cmpl {low(loc(length))}, %eax")
                put("jae " + label("bounds"))
                errors.add("bounds")
                move("%r11", loc(base))
                put("leaq (%r11,%rax,4), %rax")
                move(loc(d), "%rax")
            elif op == "load":
                move("%r11", loc(a[1]))
                put("movl (%r11), %eax")
                move(loc(a[0]), "%rax")
            elif op == "store":
                move("%r11", loc(a[0]))
                put(f"movl {low(loc(a[1]))}, %eax")
                put("movl %eax, (%r11)")
            elif op in ("invoke", "call"):
                dest, callee, args = (a[0], symbol(a[1]), a[2:]) if op == "invoke" else (
                    a[0], "outside", a[1:])
                if len(args) > len(ARG):
                    raise ValueError("too many arguments")
                for reg, x in zip(ARG, args):
                    move(reg, loc(x))
                put("call " + callee)
                if op == "invoke":
                    put("cmpl $0, toy_error(%rip)")
                    put("jne " + label("done"))
                move(loc(dest), "%rax")
            elif op == "ret":
                put(f"movl {low(loc(a[0]))}, %eax")
                put("jmp " + label("done"))
            else:
                raise ValueError(op)
    for reason, status in (("bounds", 1), ("overflow", 2)):
        if reason in errors:
            lines.append(label(reason) + ":")
            put(f"movl ${status}, toy_error(%rip)")
            put("xorl %eax, %eax")
            put("jmp " + label("done"))
    lines.append(label("done") + ":")
    if frame.space:
        put(f"addq ${frame.space}, %rsp")
    for r in reversed(frame.saved):
        put(f"popq {r}")
    put("popq %rbp")
    put("ret")
    lines.append(f".size {sym}, .-{sym}")
    return "\n".join(lines) + "\n"


def listing(name, machine, facts, home):
    frame = frame_for(home)
    lines = [f"{name} params {machine.params}"]
    for b, code in machine.layout():
        lines.append(b)
        for inst in code:
            lines.append("  " + " ".join(map(str, inst)))
    for v, (lo, hi) in facts.intervals.items():
        line = f"{v} [{lo},{hi}) -> {frame.location(home[v])}"
        lines.append(line + (" across call" if v in facts.across else ""))
    lines.append(f"save {frame.saved} slots {frame.slots} pad {frame.pad}")
    return "\n".join(lines) + "\n"
