"""Verify the success path of a closed, synchronous, two-kernel instruction set."""
from dataclasses import dataclass

PAIR = (("alloc", "c"), ("dot", "a", "w", "c"), ("alloc", "y"),
        ("post", "c", "b", "y"), ("return", "c", "y"))
ONE = PAIR[:4] + (("free", "c"), ("return", "y"))
INPLACE = PAIR[:2] + (("post!", "c", "b"), ("return", "c"))
EXTENT = dict(A=6, W=6, B=2, C=4, Y=4)


@dataclass(frozen=True)
class Cell:
    value: str | None
    owned: bool


def verify(code, want=("C", "Y")):
    """Names denote distinct abstract regions while live. Check actual spans later."""
    if want not in (("Y",), ("C", "Y")):
        raise ValueError("unsupported interface")
    slots = {x.lower(): Cell(x, False) for x in ("A", "W", "B")}
    trace = []
    for pc, ins in enumerate(code):
        def need(ok, why):
            if not ok:
                raise ValueError(f"pc={pc} {ins[0]}: {why}")

        def read(x, value):
            need(x in slots, f"no live slot {x}")
            need(slots[x].value == value, f"{x} holds {slots[x].value}, expected {value}")

        def write(x, value):
            need(x in slots and slots[x] == Cell(None, True), f"{x} not an empty allocation")
            slots[x] = Cell(value, True)

        match ins:
            case "alloc", x:
                need(x not in slots, f"live slot {x}")
                slots[x] = Cell(None, True)
            case "dot", a, w, c:
                read(a, "A")
                read(w, "W")
                write(c, "C")
            case "post", c, b, y:
                read(c, "C")
                read(b, "B")
                write(y, "Y")
            case "post!", c, b:
                read(c, "C")
                read(b, "B")
                need(slots[c].owned, f"borrowed {c}")
                slots[c] = Cell("Y", True)
            case "free", x:
                need(x in slots and slots[x].owned, f"cannot release {x}")
                del slots[x]
            case "return", *xs:
                need(pc == len(code)-1, "instructions after return")
                need(len(xs) == len(want), "arity")
                for x, value in zip(xs, want):
                    read(x, value)
                need(len(set(xs)) == len(xs), "duplicate return")
                need(set(xs) == {x for x, cell in slots.items() if cell.owned}, "orphan allocation")
            case _:
                raise ValueError(f"pc={pc}: bad instruction")
        live = " ".join(f"{k}={s.value or '_'}" for k, s in slots.items() if s.owned)
        trace.append(f"{pc} {' '.join(ins):16} {live}" + (" -> caller" if ins[0] == "return" else ""))
    if not code or code[-1][0] != "return":
        raise ValueError("missing return")
    return trace


def bind(spans):
    """Mirror pair_v1 on flat, tightly packed float arrays; lengths in bytes."""
    if len(spans) != 5:
        raise ValueError("expected five bindings")
    used = []
    for name, (start, capacity) in zip("AWBCY", spans):
        end = start + EXTENT[name]*4
        if start <= 0 or start % 4 or capacity != end-start or end >= 2**64:
            raise ValueError("bad range " + name)
        if name in "CY":
            for other, left, right in used:
                if start < right and left < end:
                    raise ValueError(f"{name} overlaps {other}")
        used.append((name, start, end))
    return used


def demo():
    for code, want in [(PAIR, ("C", "Y")), (ONE, ("Y",)), (INPLACE, ("Y",))]:
        print("\n".join(verify(code, want)))
    for bad in (PAIR[:1]+PAIR[2:], PAIR[:2]+(("free", "c"),)+PAIR[2:],
                PAIR[:-1]+(("return", "y", "c"),), INPLACE[:-1]+(("return", "c", "c"),)):
        try:
            verify(bad)
        except ValueError as exc:
            print("rejected:", exc)
        else:
            raise AssertionError(bad)
    for delta in (0, 12, 16):
        try:
            bind([(64, 24), (96, 24), (128, 8), (256, 16), (256+delta, 16)])
        except ValueError as error:
            assert delta < 16
            print(f"offset {delta}: {error}")
        else:
            assert delta == 16
            print("offset 16: separate")


if __name__ == "__main__":
    demo()
