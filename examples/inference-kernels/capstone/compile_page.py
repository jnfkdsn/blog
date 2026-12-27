"""CUDA 12.4. Compile both targets, optionally run one on a compatible device."""
from pathlib import Path
import argparse
import re
import subprocess as sp

src = Path(__file__).resolve().with_name("page.cu")
ap = argparse.ArgumentParser()
ap.add_argument("out",type=Path)
ap.add_argument("--run",choices=["89","90a"])
args = ap.parse_args()
out = args.out
out.mkdir(exist_ok=True,parents=True)
log = [sp.check_output(["nvcc","--version"],text=True).splitlines()[-2]]
for arch in ("89","90a"):
    obj = out/f"page{arch}.cubin"
    sp.run(["nvcc","-std=c++17","-arch=sm_"+arch,"-DDEVICE_ONLY","-cubin",src,"-o",obj],check=True)
    sass = sp.check_output(["cuobjdump","--dump-sass",obj],text=True)
    obj.with_suffix(".sass").write_text(sass)
    assert ("LDGSTS" if arch=="89" else "UTMALDG.2D") in sass
    log.append("sm_"+arch)
    for line in sass.splitlines():
        if re.search(r"LDGSTS|DEPBAR|UTMALDG|SYNCS|BAR.SYNC",line):
            log.append(line.split(";")[0].strip()+";")
if args.run:
    binary = out/"page"
    sp.run(["nvcc","-std=c++17","-arch=sm_"+args.run,src,"-lcuda","-o",binary],check=True)
    log.append(sp.check_output([binary.resolve()],text=True).strip())
text = "\n".join(log)+"\n"
(out/"instructions.txt").write_text(text)
print(text,end="")
