"""19. A tiny costed pattern grammar for pure integer trees on a two-address target.
Cost counts just data instructions. Assume enough fresh registers, checked binary
operations, no writes to input slots, and values consumed here for the last time.
"""
from functools import lru_cache


@lru_cache(None)
def cover(tree):
    # State -> (cost, pattern). R is a disposable register, M one memory operand,
    # I a signed i32 immediate. Leaves are ('slot', name), ('reg', name), ('lit', n).
    op, x, *tail = tree
    if op == "slot":
        return {"M": (0, str(x)), "R": (1, f"load({x})")}
    if op == "reg":
        return {"R": (0, str(x))}
    if op == "lit":
        if type(x) is not int or not -(2**31) <= x < 2**31:
            raise ValueError("expected i32")
        return {"I": (0, f"${x}"), "R": (1, f"mov(${x})")}
    if op not in ("add", "sub", "mul") or len(tail) != 1:
        raise ValueError(tree)
    left, right = cover(x), cover(tail[0])
    candidates = []

    def combine(dst, src):
        cost, a = dst["R"]
        for price, b in src.values():
            candidates.append((cost + price + 1, f"{op}({a}, {b})"))

    combine(left, right)
    if op in ("add", "mul"):
        combine(right, left)
    # x86 also has a three-operand immediate multiply with a memory source.
    if op == "mul":
        for mem, imm in ((left, right), (right, left)):
            if "M" in mem and "I" in imm:
                candidates.append((1, f"imul3({mem['M'][1]}, {imm['I'][1]})"))
    return {"R": min(candidates)}


if __name__ == "__main__":
    a, b, c = (("slot", name) for name in "abc")
    product = ("mul", b, ("lit", 4))
    subtotal = ("add", a, product)
    for t in (a, product, subtotal, ("sub", subtotal, c), ("sub", c, subtotal)):
        print(cover(t))
