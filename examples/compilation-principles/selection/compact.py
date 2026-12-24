"""Stable selection of immutable integer values. Origins are observable."""
from dataclasses import dataclass


def validate(x, mask):
    if len(x) != len(mask) or any(type(bit) is not int or bit not in (0, 1) for bit in mask):
        raise ValueError("one integer bit per input")


def serial(x, mask):
    validate(x, mask)
    return [(i, value) for i, value in enumerate(x) if mask[i]]


def scan(bits):
    """Full binary tree. Returns exclusive prefixes and the root total."""
    n = len(bits)
    width = 1
    while width < n:
        width *= 2
    tree = [0] * (2 * width)
    tree[width:width+n] = bits
    for i in range(width - 1, 0, -1):
        tree[i] = tree[2*i] + tree[2*i+1]
    total = tree[1]
    tree[1] = 0
    for i in range(1, width):
        base, left_sum = tree[i], tree[2*i]
        tree[2*i], tree[2*i+1] = base, base + left_sum
    return tree[width:width+n], total


def positions(mask, block):
    if type(block) is not int or block <= 0:
        raise ValueError("positive block size required")
    local, counts = [], []
    for start in range(0, len(mask), block):
        prefix, count = scan(mask[start:start+block])
        local.extend(prefix)
        counts.append(count)
    bases, total = scan(counts)
    return local, counts, bases, total


def exact(x, mask, block=4):
    validate(x, mask)
    local, counts, bases, total = positions(mask, block)
    result = [None] * total
    # Visit the blocks in reverse order to expose accidental order dependence.
    for b in reversed(range(len(counts))):
        for i in range(block*b, min(block*(b+1), len(x))):
            if mask[i]:
                result[bases[b] + local[i]] = (i, x[i])
    return result


@dataclass(frozen=True)
class View:
    owner: "Scratch"
    generation: int
    length: int

    def read(self, i):
        if self.generation != self.owner.generation:
            raise RuntimeError("expired view")
        if not 0 <= i < self.length:
            raise IndexError(i)
        return self.owner.slots[i]


class Scratch:
    """Serial calls only. One view, valid until the next successful selection."""
    def __init__(self, capacity):
        if type(capacity) is not int or capacity < 0:
            raise ValueError("nonnegative capacity required")
        self.slots = [None] * capacity
        self.generation = 0

    def select(self, x, mask):
        validate(x, mask)
        if len(x) > len(self.slots):
            raise ValueError("this interface requires capacity >= input length")
        self.generation += 1
        length = 0
        for i, bit in enumerate(mask):
            if bit:
                self.slots[length] = (i, x[i])
                length += 1
        return View(self, self.generation, length)


def consume(view):
    return [view.read(i) for i in range(view.length)]


def filtered_sum(x, mask):
    validate(x, mask)
    total = 0
    for i, bit in enumerate(mask):
        if bit:
            total += x[i]
    return total


def main():
    x = [8, 4, 8, 9, 4, 7, 8]
    mask = [1, 0, 1, 1, 0, 0, 1]
    keep = exact(x, mask)
    scratch = Scratch(len(x))
    first = scratch.select(x, mask)
    print("prefix, length", scan(mask))
    print("local, counts, bases, length", positions(mask, 4))
    print("owned", keep, "sum", filtered_sum(x, mask))
    print("borrowed", consume(first))
    assert keep == consume(first) == serial(x, mask)
    x[0] = 99
    second = scratch.select(x, [1, 0, 0, 0, 0, 0, 0])
    print("current", consume(second), "still owned", keep)
    print("raw storage, including invalid tail", scratch.slots)
    try:
        first.read(0)
    except RuntimeError as exc:
        print(exc)
    else:
        raise AssertionError("old view survived reuse")


if __name__ == "__main__":
    main()
