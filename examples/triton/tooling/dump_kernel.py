"""Offline Python compilation with optional per-Pass input dumps/reproducers."""
import argparse
import os
from pathlib import Path
p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True);p.add_argument('--dump',action='store_true');a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
os.environ['TRITON_CACHE_DIR']=str((a.out/'.cache').resolve())
if a.dump:
 os.environ['TRITON_ALWAYS_COMPILE']='1';os.environ['MLIR_ENABLE_DUMP']='1';os.environ['TRITON_REPRODUCER_PATH']=str((a.out/'reproducer').resolve())
import triton
import triton.language as tl
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

@triton.jit
def add_one(X,Y):
 i=tl.arange(0,128)
 tl.store(Y+i,tl.load(X+i)+1)

k=triton.compile(ASTSource(add_one,signature={'X':'*fp32','Y':'*fp32'}),target=GPUTarget('cuda',89,32),options={'num_warps':4,'num_stages':1})
for ext in ['ttir','ttgir','llir','ptx']:(a.out/('kernel.'+ext)).write_text(k.asm[ext])
print('Offline stages saved:',a.out)
