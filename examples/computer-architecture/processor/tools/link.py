"""Link trusted RV32 assembly. Only the final .text may occupy target memory."""

import argparse
import json
from pathlib import Path
from struct import unpack_from
import subprocess
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from platform32 import parse, START


def text_bytes(elf):
    # Only the ELF32 little-endian executable just produced by our linker.
    if elf[:6] != b"\x7fELF\x01\x01" or unpack_from("<HH", elf, 16) != (2, 243):
        raise ValueError("expected a linked RV32 executable")
    if unpack_from("<I", elf, 24)[0] != START or unpack_from("<I", elf, 36)[0] & 1:
        raise ValueError("wrong entry or compressed instructions enabled")
    offset = unpack_from("<I", elf, 32)[0]
    width, count, strings = unpack_from("<HHH", elf, 46)
    sections = [unpack_from("<10I", elf, offset + i * width) for i in range(count)]
    base = sections[strings][4]
    result = None
    for name, kind, flags, addr, begin, n, *_ in sections:
        label = elf[base + name :].split(b"\0", 1)[0]
        if kind in (4, 9) and n:
            raise ValueError("relocations still present")
        if flags & 2 and n:  # SHF_ALLOC
            if label != b".text" or result is not None or addr != START or flags != 6 or kind != 1:
                raise ValueError(f"unsupported allocated section {label}")
            result = elf[begin : begin + n]
    if not result:
        raise ValueError("missing code")
    return result


def build(files, initial, report=False):
    with tempfile.TemporaryDirectory() as temp:

        def run(*command):
            return subprocess.check_output(command, cwd=temp, text=True, timeout=30)

        objects = []
        for i, f in enumerate(files):
            obj = f"part{i}.o"
            run("llvm-mc-14", "-triple=riscv32", "-filetype=obj", Path(f).resolve(), "-o", obj)
            objects.append(obj)
            if report:
                print(run("llvm-objdump-14", "-dr", "-M", "no-aliases", obj).rstrip())
        run(
            "ld.lld-14",
            "-m",
            "elf32lriscv",
            "-Ttext=0x1000",
            "--no-relax",
            "--fatal-warnings",
            "-e",
            "_start",
            "-o",
            "linked.elf",
            *objects,
        )
        if report:
            print(run("llvm-objdump-14", "-dr", "-M", "no-aliases", "linked.elf").rstrip())
        code = text_bytes((Path(temp) / "linked.elf").read_bytes())
    doc = {
        "entry": START,
        "args": initial["args"],
        "text": [[START, code.hex(" ")]],
        "data": initial["data"],
    }
    parse(doc)
    return doc


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("sources", nargs="+")
    p.add_argument("--state", type=Path, help="reuse args and data from this JSON")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    initial = json.loads(args.state.read_text()) if args.state else {"args": [], "data": []}
    image = build(args.sources, initial, True)
    with args.out.open("x") as dest:
        print(json.dumps(image, indent=2), file=dest)
