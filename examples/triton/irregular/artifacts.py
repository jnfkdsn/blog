"""Save the same compiler stages for each irregular access kernel."""
import hashlib
import re
import tempfile
import triton
import subprocess
from pathlib import Path


def save_kernel(k,path,tool):
    path.mkdir(parents=True,exist_ok=True)
    for ext in ('ttir','ttgir','llir','ptx'):
        (path/f'kernel.{ext}').write_text(k.asm[ext])
    commands=[]
    if tool:
        before=[str(tool),str(path/'kernel.ttir'),
                '--convert-triton-to-tritongpu=target=cuda:89 num-warps=4 threads-per-warp=32 num-ctas=1','--verify-each']
        pre=subprocess.check_output(before,text=True)
        (path/'before_coalesce.mlir').write_text(pre); commands.append(before)
        after=[str(tool),str(path/'before_coalesce.mlir'),'--tritongpu-coalesce','--verify-each']
        post=subprocess.check_output(after,text=True)
        (path/'after_coalesce.mlir').write_text(post); commands.append(after)
    cuobjdump=Path(triton.__file__).parent/'backends/nvidia/bin/cuobjdump'
    with tempfile.TemporaryDirectory() as tmp:
        cubin=Path(tmp)/'kernel.cubin'; cubin.write_bytes(k.asm['cubin'])
        sass=subprocess.check_output([str(cuobjdump),'--dump-sass',str(cubin)],text=True)
    (path/'kernel.sass.txt').write_text(sass)
    return dict(n_regs=k.n_regs,shared=k.metadata.shared,
                ptx_loads=[s.strip() for s in k.asm['ptx'].splitlines() if 'ld.global' in s],
                ptx_shared=[s.strip() for s in k.asm['ptx'].splitlines() if re.search(r'(ld|st)\.shared|shfl\.',s)],
                sass_memory=[s.strip() for s in sass.splitlines() if re.search(r'\b(LDG|STG|LDS|STS|SHFL)',s)],
                ptx_sha256=hashlib.sha256(k.asm['ptx'].encode()).hexdigest(),commands=commands)
