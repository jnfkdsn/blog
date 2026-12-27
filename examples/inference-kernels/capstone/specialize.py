"""Read locally built Triton and FA2 artifacts. Match the two specializations used here."""
import argparse
from pathlib import Path
import re
import subprocess as sp


def sass(path):
    return sp.check_output(["cuobjdump","--dump-sass",path],text=True)


def excerpt(ptx,so):
    src = ptx.read_text()
    tree = sass(ptx.with_suffix(".cubin"))
    loads = [l for l in src.splitlines() if "ld.global.v4.b32" in l]
    assert len(loads)==8 and tree.count("FADD ")==38 and tree.count("SHFL.BFLY")==7
    lines = ["Triton 3.5.0, second _sum (one CTA)"]
    for line in src.splitlines():
        if any(k in line for k in ("tid.x", "shl.b32", "and.b32", "or.b32", "mad.wide.u32",
                                   "add.s64", "ld.global.v4.b32")):
            lines.append(line.strip())
    lines.append("Thread accumulation and shuffle additions, SM89")
    for line in tree.splitlines():
        if any(k in line for k in ("LDG.E.128","FADD ","SHFL.BFLY","STS ","LDS ")):
            lines.append(line.split(";")[0].strip()+";")
    section, = [s for s in sass(so).split("Function : ")
                if "WithPaged" in s[:65] and "MaskModeE1ELj16ELj1ELj1ELj8ELj8ELj1ELj4" in s[:185]]
    lines.extend(["FlashInfer 0.5.2, causal FA2 paged prefill NHD BF16, SM89",section.splitlines()[0]])
    loop = section[section.index("/*19a0*/"):section.index("/*3470*/")]
    assert loop.count("HMMA.16816.F32.BF16")==33 and "BRA 0x19a0" in section
    lines.extend(l.split(";")[0].strip()+";" for l in section.splitlines()
                 if "HMMA." in l or "BRA 0x19a0" in l)
    return "\n".join(lines)+"\n"


if __name__=="__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("ptx",type=Path)
    ap.add_argument("so",type=Path)
    args = ap.parse_args()
    print(excerpt(args.ptx,args.so),end="")
