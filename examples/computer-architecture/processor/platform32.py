"""Image layout and observable effects. No decoder or ALU here."""

from dataclasses import dataclass
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
START, END, TOP = 0x1000, 0x1800, 0x9000
MASK = 0xFFFFFFFF
RAM = ((0x2000, 0x3000), (0x8000, TOP))


@dataclass(frozen=True)
class Image:
    code: tuple  # sorted (pc, word) pairs; no implicit instructions
    args: tuple
    initial: bytes  # flat address space, mapped portions only


class State:
    def __init__(self, image):
        self.code = dict(image.code)
        self.x = [0, END, TOP] + [0] * 29
        self.x[10 : 10 + len(image.args)] = image.args
        self.mem = bytearray(image.initial)
        self.pc = START
        self.seq = self.accesses = 0


@dataclass(frozen=True)
class Access:
    kind: str  # R or W
    address: int
    value: int
    mask: int = 15  # all four byte lanes


@dataclass(frozen=True)
class Event:
    seq: int
    pc: int
    word: int | None
    status: str  # commit, end or the cause of a fault
    next_pc: int | None = None
    rd: tuple | None = None  # (nonzero destination, result)
    access: Access | None = None
    bad: int | None = None


def parse(doc, *, probe=False):
    """Load final little-endian bytes, never an object file awaiting relocation."""
    from spec.reference import supported

    if not isinstance(doc, dict) or set(doc) != {"entry", "args", "text", "data"}:
        raise ValueError("expected entry, args, text, data")
    if type(doc["entry"]) is not int or doc["entry"] != START:
        raise ValueError("entry must be 4096")
    args = doc["args"]
    if (
        not isinstance(args, list)
        or len(args) > 8
        or any(type(x) is not int or not -(1 << 31) <= x <= MASK for x in args)
    ):
        raise ValueError("expected up to eight 32-bit arguments")
    code, data = {}, bytearray(TOP)
    for key in ("text", "data"):
        if not isinstance(doc[key], list):
            raise ValueError("expected a list of segments")
        used = set()
        for row in doc[key]:
            if (
                not isinstance(row, list)
                or len(row) != 2
                or type(row[0]) is not int
                or not isinstance(row[1], str)
            ):
                raise ValueError("expected [address, hex bytes]")
            a, digits = row
            raw = bytes.fromhex(digits)
            end = a + len(raw)
            if not raw or not used.isdisjoint(range(a, end)):
                raise ValueError("empty or overlapping segment")
            if key == "text":
                if a % 4 or end % 4 or not START <= a < end <= END:
                    raise ValueError("instruction segment outside aligned ROM")
                for pc in range(a, end, 4):
                    word = int.from_bytes(raw[pc - a : pc - a + 4], "little")
                    if not probe and not supported(word):
                        raise ValueError(f"outside_subset at {pc:#x}: {word:08x}")
                    code[pc] = word
            else:
                if not 0x2000 <= a < end <= 0x3000:
                    raise ValueError("initial data must be in the ordinary data segment")
                data[a:end] = raw
            used.update(range(a, end))
    if START not in code:
        raise ValueError("missing entry word")
    return Image(tuple(sorted(code.items())), tuple(x & MASK for x in args), bytes(data))


def load(name, *, probe=False):
    path = Path(name)
    if not path.suffix:
        path = ROOT / "images" / (name + ".json")
    return parse(json.loads(path.read_text()), probe=probe)
