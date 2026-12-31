"""Run from any directory. Default: check saved observations without an HDL tool."""
import argparse
import json
from itertools import product
from pathlib import Path
from random import Random
import os
import shutil
import subprocess
import tempfile

from numbers_lab import check, signed

ROOT = Path(__file__).resolve().parent
SAMPLE = ROOT / "results/multiply.json"
SIGNALS = "tick state left p u v in_ready out_valid result qa qb value carry overflow lt ltu rc pc rs ps".split()
INPUTS = "reset in_valid out_ready a b sub we dst ra rb wd".split()


def lesson(pauses=(6, 7)):
    """Offer two pairs back to back, under the specified four-bit protocol."""
    pauses = set(pauses)
    def delivery(start):
        # Four iteration edges, then the first edge the consumer accepts.
        t = start + 5
        while t in pauses:
            t += 1
        return t

    second = delivery(1) + 1  # no acceptance on the retiring edge
    last = delivery(second)
    for t in range(1, last + 2):
        a,b = (13,11) if t == 1 else (7,3) if t <= second else (0,0)
        yield (0, int(t<=second), int(t not in pauses), a, b, 0, int(t<=3),
               3 if t<3 else 0, 3, 0, {1:5,2:9,3:15}.get(t,0))


def vectors(w):
    """Issue every 4-bit pair and a reproducible selection at other widths."""
    rng = Random(310+w)
    size = 1 << w
    edge = sorted({0,1,size//2-1,size//2,size-2,size-1})
    pairs = list(product(range(size) if w<=4 else edge, repeat=2))
    if w>4:
        pairs.extend((rng.randrange(size),rng.randrange(size)) for _ in range(80))
    for x,y in pairs:
        # Keep one offer only until accepted, then let result wait 0..3 cycles.
        last = w+1+rng.randrange(4)
        for i in range(last+1):
            yield (0,int(i==0),int(i==last),x,y,i%2,rng.randrange(2),
                   rng.randrange(32),rng.randrange(32),rng.randrange(32),rng.randrange(size))
    # Two cancelled operations: one still computing, one holding a result.
    for elapsed in [0,w]:
        for j in range(elapsed+1):
            yield (0,int(j==0),0,1,1,0,1,1,1,1,1)
        yield (1,1,1,0,0,0,1,1,1,1,1)
        yield (0,0,1,0,0,0,0,0,1,1,0)


def simulate(tmp, w, stimuli, dump):
    # IVL_DIR is only for a locally unpacked installation of Icarus.
    home = os.environ.get("IVL_DIR")
    ivl = ["iverilog", *(["-B", home] if home else []), "-g2012", "-s", "bench",
           f"-Pbench.W={w}", "-o", "bench", *sorted((ROOT/"rtl").glob("*.sv")),
           ROOT/"tests/bench.sv"]
    subprocess.run(ivl, check=True, cwd=tmp, timeout=30)
    (tmp/"vectors.txt").write_text("".join(" ".join(map(str,(k,*s)))+"\n"
                                           for k,s in enumerate(stimuli,1)))
    cmd = ["vvp", *(["-M",home] if home else []), "bench"]
    if dump:
        cmd.append("+dump")
    try:
        output = subprocess.check_output(cmd, cwd=tmp, text=True, timeout=30)
    except subprocess.CalledProcessError as err:
        raise RuntimeError(f"vvp failed at the end of this trace:\n{err.output[-800:]}") from err
    records = []
    for s,line in zip(stimuli, (l for l in output.splitlines() if l.startswith("S ")), strict=True):
        # int() rejects X and Z on sampled signals.
        rec = dict(zip(SIGNALS,map(int,line.split()[1:]),strict=True))
        rec.update(zip(INPUTS,s,strict=True))
        records.append(rec)
    if dump:
        shutil.copyfile(tmp/"wave.vcd",dump)
    return records


def review(w, records, stimuli):
    mask = (1 << w)-1
    regs = [0]*32
    outstanding = None
    waiting = None
    completed = cancelled = 0
    for t,(r,stim) in enumerate(zip(records,stimuli,strict=True),1):
        def expect(key, value):
            if r[key] != value:
                raise AssertionError(f"w={w} edge={t} {key}: {r[key]} != {value}")
        expect("tick",t)
        for name,value in zip(INPUTS,stim,strict=True):
            expect(name,value)
        reset, valid, ready, x,y,sub,we,dst,ra,rb,wd = stim
        # A blocked sender must keep both valid and operands through acceptance.
        if waiting is not None and not reset and (not valid or (x,y) != waiting):
            raise AssertionError(f"w={w} edge={t}: dropped or changed offer {waiting}")
        waiting = (x,y) if valid and not reset and not r["in_ready"] else None

        # The register reads are sampled just before this edge's write.
        expect("qa",regs[ra])
        expect("qb",regs[rb])
        if reset:
            regs = [0]*32
        elif we and dst:
            regs[dst]=wd

        # Check against unbounded arithmetic, not one RTL adder against another.
        a,b = signed(x,w),signed(y,w)
        expect("value", (x-y if sub else x+y) & mask)
        expect("carry", int(x>=y if sub else x+y>mask))
        expect("overflow", int(not -(1<<(w-1)) <= (a-b if sub else a+b) < (1<<(w-1))))
        if sub:
            expect("lt",int(a<b))
            expect("ltu",int(x<y))
        for net in ("r","p"):
            expect(net+"s",(x+y+sub)&mask)
            for i in range(1,w+1):
                m = (1<<i)-1
                if (r[net+"c"]>>i)&1 != ((x&m)+(y&m)+sub)>>i:
                    raise AssertionError((w,t,net,i))
            if r[net+"c"]&1 != sub:
                raise AssertionError("carry input")

        # Derive the expected state from the accepted operands and elapsed edges.
        if outstanding is None:
            state = 0
        else:
            start,lhs,rhs = outstanding
            k = min(w,t-start-1)
            state = 1 if k<w else 2
            expect("left",w-k)
            expect("p",lhs * (rhs % (1<<k)))
            expect("u",lhs << k)
            expect("v",rhs >> k)
        expect("state",state)
        expect("in_ready",int(not reset and state==0))
        expect("out_valid",int(not reset and state==2))
        if reset:
            cancelled += int(outstanding is not None)
            outstanding = None
        elif state==2:
            expect("result",lhs*rhs)
            if ready:
                completed += 1
                outstanding = None
        elif state==0 and valid:
            outstanding = (t,x,y)
    if waiting is not None:
        raise AssertionError(f"trace ends with blocked input {waiting}")
    if outstanding:
        raise AssertionError("undelivered result")
    return completed,cancelled


def review_lesson(records, stimuli):
    counts = review(4, records, stimuli)
    seen = [(r["a"], r["b"]) for r in records if r["in_valid"] and r["in_ready"]]
    if seen != [(13,11), (7,3)] or counts != (2, 0):
        raise AssertionError(f"expected two complete multiplications, got {seen}, {counts}")
    return counts


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rtl",action="store_true",help="also compile and run Icarus Verilog")
    parser.add_argument("--vcd",type=Path,help="write a new waveform of the short run (implies --rtl)")
    parser.add_argument("--record",type=Path,help="save a new short sample instead of comparing (implies --rtl)")
    parser.add_argument("--pause", type=int, nargs="*", metavar="TICK",
                        help="with --record, override the consumer's blocked edges (default: 6 7)")
    args = parser.parse_args()
    if args.pause is not None and (not args.record or any(t<1 for t in args.pause)):
        parser.error("--pause requires --record and positive edge numbers")
    for path in (args.vcd,args.record):
        if path and path.exists():
            parser.error(f"refusing to overwrite {path}")
    if args.vcd and args.record and args.vcd.resolve()==args.record.resolve():
        parser.error("use distinct paths")
    check()
    short = list(lesson() if args.pause is None else lesson(args.pause))
    saved = json.loads(SAMPLE.read_text()) if not args.record else None
    if saved is not None:
        print("recorded trace: completed / cancelled", review_lesson(saved,short))
    if not (args.rtl or args.vcd or args.record):
        return
    with tempfile.TemporaryDirectory() as name:
        tmp = Path(name)
        current = simulate(tmp,4,short,args.vcd)
        review_lesson(current,short)
        if saved is not None and saved!=current:
            raise AssertionError("lesson trace differs")
        if args.record:
            args.record.write_text("[\n"+",\n".join(json.dumps(r) for r in current)+"\n]\n")
        print(f"live RTL: {len(current)} edges checked")
        for w in (1,4,5,32):
            s=list(vectors(w))
            done,cancelled=review(w,simulate(tmp,w,s,None),s)
            print(f"W={w}: {len(s)} edges, {done} products, {cancelled} resets with work pending")


if __name__ == "__main__":
    main()
