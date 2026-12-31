"""Author controls for the published machines, independent of the open-ended lab."""

import argparse
from dataclasses import replace
from itertools import product
import json
import tempfile

from cores.compare import compare
from cores.icarus import Icarus
from platform32 import load, parse, ROOT, MASK


def require(truth, detail):
    if not truth:
        raise AssertionError(detail)


def word_image(words, args=(), probe=False):
    return parse(
        {
            "entry": 4096,
            "args": list(args),
            "data": [],
            "text": [[a, w.to_bytes(4, "little").hex()] for a, w in words],
        },
        probe=probe,
    )


def verify(sim):
    total = 0

    def trial(image, expected="end", waits=((0, 0),), fail=None, limit=400):
        nonlocal total
        rows = sim.run(image, waits, fail, limit) if sim else None
        run = compare(image, waits, fail, limit, rows)
        require(run.status == expected, (run.status, expected))
        total += 1
        return run

    base = load("sum")
    for n, stride in product((0, 1, 2, 5), (4, 16, 64)):
        values = [MASK, 2, 3, 4, 5][:n]
        m = bytearray(base.initial)
        for i, x in enumerate(values):
            addr = 8192 + i * stride
            m[addr : addr + 4] = x.to_bytes(4, "little")
        image = replace(base, args=(8192, n, 8960, stride), initial=bytes(m))
        golden = None
        for script in (((0, 0),), ((2, 1),), ((0, 3), (2, 0), (1, 2))):
            run = trial(image, waits=script)
            s = run.state
            require(s.seq == 5 + 5 * n and s.accesses == n + 1, (n, s.seq))
            delay = sum(sum(script[i % len(script)]) for i in range(n + 1))
            require(len(run.trace) - 1 == 4 * s.seq + n + 1 + delay, n)
            require(s.x[10] == int.from_bytes(s.mem[8960:8964], "little") == sum(values) & MASK, n)
            if golden is None:
                golden = run.events
            require(run.events == golden, script)
    print("sum: 36 runs, 12 inputs x 3 schedules")

    for i, addr in enumerate((8192, 8196, 8960)):
        run = trial(base, "response", ((2, 1),), (i, addr))
        require(run.state.seq == (2, 7, 12)[i] and run.events[-1].bad == addr, i)
        require(run.state.mem == base.initial, i)
    require(trial(base, fail=(2, 8192)).state.x[10] == 8, "different address")
    require(trial(base, "limit", ((2, 1),), limit=63).state.mem == base.initial, "before W")
    require(trial(base, "limit", ((2, 1),), limit=64).state.mem != base.initial, "after W")
    require(trial(load("hand")).state.x[10] == 6, "hand")

    nested = trial(load("nested"), waits=((0, 1), (1, 0)))
    require(nested.state.x[1:3] == [6144, 36864] and nested.state.x[10] == 21, "ABI")
    require([e.pc for e in nested.events if e.access] == [0x1004, 0x1008, 0x1010, 0x1018], "frame")

    ret = 0x8067
    # jalr a0,0(a0): linking must read the old a0 and clear only bit 0.
    code = [(4096, 0x00050567), (4104, ret)]
    require(trial(word_image(code, [4105])).state.x[10] == 4100, "old base")
    trap = trial(word_image(code, [4107]), "target_align")
    require(trap.state.x[10] == 4107 and trap.events[-1].bad == 4106, "no link")
    hole = trial(word_image(code, [4101]), "fetch")
    require(hole.state.x[10] == 4100 and hole.state.seq == 1, "link before hole")
    # beq a0,x0,+2; ret
    code = [(4096, 0x00050163), (4100, ret)]
    trial(word_image(code, [0]), "target_align")
    trial(word_image(code, [1]))
    trial(word_image([(4096, 0x0000006F)]), "limit", limit=20)
    # A negative JAL and a backwards branch both use the current PC.
    back = trial(word_image([(4096, 0x0080006F), (4100, ret), (4104, 0xFFDFF06F)]))
    require(back.state.seq == 3, "jump")
    # lw x0,0(a0) must still access memory.
    code = [(4096, 0x00052003), (4100, ret)]
    require(trial(word_image(code, [8192])).state.accesses == 1, "discarded load")
    trial(word_image(code, [8192]), "response", fail=(0, 8192))
    for addr, cause in [
        (8193, "data_align"),
        (4096, "data_range"),
        (12288, "data_range"),
        (MASK, "data_align"),
        (0x8FFC, "end"),
    ]:
        trial(word_image(code, [addr]), cause)
    # Store, reload, branch past a write. A failed store must expose no new bytes.
    words = [
        (4096, 0x00B52023),
        (4100, 0x00052283),
        (4104, 0x00B28463),
        (4108, 0x00000513),
        (4112, ret),
    ]
    img = word_image(words, [0x2000, MASK])
    same = trial(img, waits=((3, 2), (0, 0)))
    require(
        same.state.x[5] == MASK and same.state.x[10] == 8192 and same.state.seq == 4, "same address"
    )
    require(trial(img, "response", fail=(0, 8192)).state.mem == img.initial, "failed store")
    for word in (0x00151513, 0x02000033, 0x1067, 0, 0xFFFFFFFF):
        try:
            word_image([(4096, word)])
        except ValueError as exc:
            require("outside_subset" in str(exc), word)
        else:
            raise AssertionError(word)
        trial(word_image([(4096, word)], probe=True), "outside_subset")

    plus = load("plus")
    values = [-(2**31), -(2**31) + 1, -7, -1, 0, 1, 7, 2**31 - 2, 2**31 - 1]
    count = 0
    for x, y in product(values, repeat=2):
        run = trial(replace(plus, args=(x & MASK, y & MASK)))
        overflow = not -(2**31) <= x + y < 2**31
        count += overflow
        expected = [0, 2] if overflow else [(x + y) & MASK, 0]
        require(run.state.x[10:12] == expected and run.state.seq == 7, (x, y))
    print("checked add: 81 pairs,", count, "overflows")
    print("machine comparisons:", total, "including RTL" if sim else "Python only")


def check_linker():
    from tools.link import build

    for name in ("sum", "nested", "plus"):
        root = ROOT / "images"
        sources = [root / (name + ".s")]
        if name == "nested":
            sources.append(root / "twice.s")
        doc = json.loads((root / (name + ".json")).read_text())
        require(build(sources, doc) == doc, name)
    print("reassembled and linked: sum nested plus")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--rtl", action="store_true")
    parser.add_argument("--link", action="store_true")
    args = parser.parse_args()
    if args.link:
        check_linker()
    with tempfile.TemporaryDirectory() as directory:
        verify(Icarus(directory) if args.rtl else None)
