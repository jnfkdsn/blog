"""Decode pre-edge pin samples and post-edge registers from the SV environment."""

import os
from pathlib import Path
import shutil
import subprocess
from platform32 import ROOT, RAM, State, Event, Access
from memory.port import Pins
from cores.compare import Row

CAUSE = (
    "none",
    "commit",
    "end",
    "fetch",
    "outside_subset",
    "target_align",
    "data_align",
    "data_range",
    "response",
)


def observations(lines):
    seq = 0
    for line in lines:
        if not line.startswith("T "):
            continue
        fields = line.split()[1:]
        if len(fields) != 53:
            raise ValueError(line)
        # T cycle phase pc ir status ... tx ... next_pc x1..x31
        (
            cycle,
            stage,
            pc,
            ir,
            status,
            bad,
            nxt,
            we,
            dest,
            val,
            access,
            store,
            address,
            data,
            tx,
            req,
            grant,
            reply,
            error,
            read,
            sent,
            after,
            *regs,
        ) = [int(x, 10 if i in (0, 1, 4, 14) else 16) for i, x in enumerate(fields)]
        name = "FDXMW"[stage]
        if bool(sent) != (name == "M" and not req):
            raise AssertionError(f"unexpected sent bit at {cycle}")
        pins = None
        if name == "M":
            pins = Pins(
                tx,
                bool(store),
                address,
                data,
                bool(req),
                bool(grant),
                bool(reply),
                bool(error),
                read,
            )
        event = None
        if status == 1:
            rd = (dest, val) if we else None
            effect = None
            if access:
                effect = Access("W", address, data) if store else Access("R", address, val)
            event = Event(seq, pc, ir, "commit", nxt, rd, effect)
        elif status:
            event = Event(
                seq,
                pc,
                None if stage == 0 else ir,
                CAUSE[status],
                bad=None if status in (2, 4) else bad,
            )
        yield Row(cycle, seq, pc, name, pins, event), after, [0, *regs]
        if status == 1:
            seq += 1


class Icarus:
    """Keep the compiled design for a batch of independent simulations."""

    def __init__(self, work):
        self.work = Path(work)
        home = os.environ.get("IVL_DIR")
        self.vvp = ["vvp", *(["-M", home] if home else []), "cpu"]
        sources = [ROOT / "rtl" / f for f in ("core.sv", "word.sv", "registers.sv")]
        subprocess.run(
            [
                "iverilog",
                *(["-B", home] if home else []),
                "-g2012",
                "-s",
                "cpu",
                "-o",
                "cpu",
                *sources,
                ROOT / "tests/cpu.sv",
            ],
            cwd=work,
            check=True,
            timeout=30,
        )

    def run(self, image, waits, fail, limit, dump=None):
        if not 1 <= len(waits) <= 256:
            raise ValueError("use 1..256 wait pairs")
        s = State(image)
        index, addr = fail if fail else (-1, 0)
        with (self.work / "input.txt").open("w") as f:
            print(limit, len(waits), index, f"{addr:x}", file=f)
            for g, r in waits:
                print(g, r, file=f)
            print(len(image.code), file=f)
            for pc, w in image.code:
                print(f"{pc:x} {w:x}", file=f)
            for lo, hi in RAM:
                for a in range(lo, hi, 4):
                    print(f"{int.from_bytes(s.mem[a : a + 4], 'little'):x}", file=f)
            for x in s.x[1:]:
                print(f"{x:x}", file=f)
        proc = subprocess.run(
            self.vvp + (["+dump"] if dump else []),
            cwd=self.work,
            stdout=subprocess.PIPE,
            text=True,
            timeout=60,
        )
        if proc.returncode:
            raise RuntimeError(proc.stdout[-1000:])
        if dump:
            with (self.work / "cpu.vcd").open("rb") as src, Path(dump).open("xb") as dst:
                shutil.copyfileobj(src, dst)
        return observations(proc.stdout.splitlines())
