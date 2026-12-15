"""Compile block-programming examples; --check separately runs GPU value checks."""
import argparse
import hashlib
import json
import os
from pathlib import Path

import triton
import triton.language as tl
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

HERE = Path(__file__).resolve().parent

@triton.jit
def add_tiles(x, y, z, n, BLOCK: tl.constexpr):
    start = tl.program_id(0) * BLOCK
    i = start + tl.arange(0, BLOCK)
    valid = i < n
    a = tl.load(x + i, mask=valid, other=0)
    b = tl.load(y + i, mask=valid, other=0)
    tl.store(z + i, a + b, mask=valid)

@triton.jit
def row_max(x, out, COLS: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, BLOCK)
    values = tl.load(x + row * COLS + col, mask=col < COLS, other=-float("inf"))
    result = tl.max(values, axis=0)
    tl.store(out + row, result)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, default=HERE.parent/'runs/program_model')
    p.add_argument('--check', action='store_true')
    args = p.parse_args()
    if triton.__version__ != '3.8.0':
        raise RuntimeError('Use Triton 3.8.0')
    args.output.mkdir(parents=True, exist_ok=True)
    os.environ['TRITON_CACHE_DIR'] = str((args.output/'.cache').resolve())
    cases = [('add4',add_tiles,{'x':'*fp32','y':'*fp32','z':'*fp32','n':'i32','BLOCK':'constexpr'},{'BLOCK':4}),
             ('max8',row_max,{'x':'*fp32','out':'*fp32','COLS':'constexpr','BLOCK':'constexpr'},{'COLS':5,'BLOCK':8})]
    records=[]
    for name,fn,sig,constants in cases:
        k=triton.compile(ASTSource(fn,sig,constexprs=constants),target=GPUTarget('cuda',89,32),options={'num_warps':4})
        folder=args.output/name;folder.mkdir(exist_ok=True)
        for stage in ['ttir','ttgir','llir','ptx']:
            (folder/f'kernel.{stage}.txt').write_text(k.asm[stage])
        records.append({'case':name,'signature':sig,'constexprs':constants,'shared_bytes':k.metadata.shared})
    checks=[]
    if args.check:
        import torch
        if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (8,9):
            raise RuntimeError('This device check requires sm_89')
        for n in [1,4,10,13]:
            x=torch.arange(n,device='cuda',dtype=torch.float32);y=-2*x
            out=torch.full((n+8,),91.,device='cuda')
            add_tiles[(triton.cdiv(n,4),)](x,y,out,n,BLOCK=4)
            torch.testing.assert_close(out[:n],x+y);assert (out[n:]==91).all()
            checks.append({'kernel':'add','n':n,'guard_unchanged':True})
        x=torch.tensor([[-4.,-9.,-2.,-6.,-3.],[-8.,-7.,-6.,-5.,-4.],[-1.,-3.,-2.,-9.,-5.]],device='cuda')
        out=torch.full((11,),91.,device='cuda')
        row_max[(3,)](x,out,COLS=5,BLOCK=8)
        torch.testing.assert_close(out[:3],x.max(1).values);assert (out[3:]==91).all()
        checks.append({'kernel':'row_max','shape':[3,5],'all_negative':True,'guard_unchanged':True})
        torch.cuda.synchronize()
    record={'triton':triton.__version__,'source_commit':'c01b6774b1865984607d89d89d3a10833de92037','target':'sm_89','cases':records,'device_checks':checks,
            'observer_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    (args.output/'report.json').write_text(json.dumps(record,indent=2)+'\n')
    print(json.dumps(record,indent=2))

if __name__=='__main__': main()
