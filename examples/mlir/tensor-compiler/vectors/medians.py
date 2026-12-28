"""Recompute the table from 12 complete, rotated rounds per input size."""
from pathlib import Path
from statistics import median
import sys

variants = ["scalar", "auto", "masked", "split"]
sizes = [7, 11, 1024, 65536, 65539, 4194304]


def report(text):
    lines = text.splitlines()
    if not text.endswith("\n") or len(lines)!=1+len(sizes)*12*4 or \
            lines[0]!="N round position variant repeats total_ns":
        raise ValueError("expected a complete file from line.c")
    print("nanoseconds/call: min / median / max")
    for i,n in enumerate(sizes):
        samples = {v:[] for v in variants}
        count = min(200000,max(3,(1<<23)//n))
        for r in range(12):
            for p in range(4):
                row=1+48*i+4*r+p
                v=variants[(r+p)%4]
                *head, elapsed=lines[row].split()
                if head!=[str(n),str(r),str(p),v,str(count)] or int(elapsed)<=0:
                    raise ValueError(f"invalid sample at line {row+1}")
                samples[v].append(int(elapsed)/count)
        for v,x in samples.items():
            print(f"{n:7} {v:7} {min(x):11.3f} {median(x):11.3f} {max(x):11.3f}")


if __name__=="__main__":
    path = Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).with_name("samples.txt")
    report(path.read_text())
