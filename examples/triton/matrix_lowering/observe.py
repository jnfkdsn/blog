"""Follow one dot from target selection to shared operands and native MMA."""
import argparse
import json
import os
import re
import subprocess
from pathlib import Path
import triton
import triton.language as tl
from triton.compiler import ASTSource
from triton.backends.compiler import GPUTarget
from triton._C.libtriton import ir, nvidia
HERE = Path(__file__).resolve().parent

@triton.jit
def matmul(a, b, bias, c, m, n, k, BN: tl.constexpr, TRANS: tl.constexpr, EP: tl.constexpr):
    i = tl.arange(0, 32)
    j = tl.arange(0, BN)
    r = tl.arange(0, 32)
    av = tl.load(a + i[:, None] * 32 + r[None, :], (i[:, None] < m) & (r[None, :] < k), other=0)
    if TRANS:
        # Read the physically stored [N,K] block, then present a [K,N] value.
        bt = tl.load(b + j[:, None] * 32 + r[None, :], (j[:, None] < n) & (r[None, :] < k), other=0)
        bv = tl.trans(bt)
    else:
        bv = tl.load(b + r[:, None] * BN + j[None, :], (r[:, None] < k) & (j[None, :] < n), other=0)
    result = tl.dot(av, bv, input_precision='ieee', out_dtype=tl.float32)
    if EP:
        v = tl.load(bias + j, j < n, other=0)
        result = tl.maximum(2.0 * result + v[None, :], 0.0)
    tl.store(c + i[:, None] * BN + j[None, :], result, (i[:, None] < m) & (j[None, :] < n))

def clean(path, dest):
    ctx=ir.context(); ir.load_dialects(ctx); nvidia.load_dialects(ctx)
    mod=ir.parse_mlir_module(str(path.resolve()),ctx); mod.context=ctx
    dest.write_text(mod.str_nodebug())

def native(opt, source, dest, flags):
    cmd=[str(opt.resolve()),str(source.resolve()),*flags,'--verify-each']
    p=subprocess.run(cmd,capture_output=True,text=True,check=True)
    dest.write_text(p.stdout); dest.with_suffix('.log.txt').write_text(p.stderr)

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--triton-opt',required=True,type=Path)
    ap.add_argument('--out',type=Path,default=HERE.parent/'results/matrix_lowering')
    ap.add_argument('--check',action='store_true'); ap.add_argument('--num-warps',type=int,default=4)
    args=ap.parse_args(); assert triton.__version__=='3.8.0'; args.out.mkdir(parents=True,exist_ok=True)
    os.environ.setdefault('TRITON_CACHE_DIR',str(HERE.parent/'.cache/matrix_lowering'))
    if args.check: import torch
    configs=[('main',32,False,False,'fp16'),('wide',64,False,False,'fp16'),('transposed',32,True,False,'fp16'),('epilogue',32,False,True,'fp16'),('ieee',32,False,False,'fp32')]
    report={'triton':triton.__version__,'commit':'c01b6774b1865984607d89d89d3a10833de92037','target':'sm_89','gpu':args.check,'num_warps':args.num_warps,'cases':{}}
    for name,bn,trans,ep,dtype in configs:
        d=args.out/name;d.mkdir(parents=True,exist_ok=True)
        signature={'a':'*'+dtype,'b':'*'+dtype,'bias':'*fp32','c':'*fp32','m':'i32','n':'i32','k':'i32','BN':'constexpr','TRANS':'constexpr','EP':'constexpr'}
        kernel=triton.compile(ASTSource(matmul,signature,constexprs={'BN':bn,'TRANS':trans,'EP':ep}),target=GPUTarget('cuda',89,32),options={'num_warps':args.num_warps})
        for ext in ['ttir','ttgir','llir','ptx']:(d/f'kernel.{ext}').write_text(kernel.asm[ext])
        clean(d/'kernel.ttir',d/'ttir.mlir');clean(d/'kernel.ttgir',d/'ttgir.mlir')
        prefix=[f'--convert-triton-to-tritongpu=target=cuda:89 num-warps={args.num_warps}','--tritongpu-coalesce','--tritongpu-F32DotTC=emu-tf32=true','--triton-nvidia-gpu-plan-cta','--tritongpu-remove-layout-conversions','--tritongpu-optimize-thread-locality']
        native(args.triton_opt,d/'ttir.mlir',d/'before.mlir',prefix)
        native(args.triton_opt,d/'before.mlir',d/'mma.mlir',['--tritongpu-accelerate-matmul'])
        native(args.triton_opt,d/'mma.mlir',d/'operands.mlir',['--tritongpu-remove-layout-conversions','--tritongpu-optimize-dot-operands'])
        native(args.triton_opt,d/'operands.mlir',d/'shared.mlir',['--tritongpu-reduce-data-duplication','--canonicalize'])
        native(args.triton_opt,d/'ttgir.mlir',d/'allocated.mlir',['--allocate-shared-memory-nv=compute-capability=89 ptx-version=88'])
        native(args.triton_opt,d/'allocated.mlir',d/'lowered.mlir',['--convert-triton-gpu-to-llvm=compute-capability=89 ptx-version=88','--reconcile-unrealized-casts'])
        ptx=kernel.asm['ptx'];row={'BN':bn,'transposed_storage':trans,'epilogue':ep,'dtype':dtype,'shared_bytes':kernel.metadata.shared,'mma':re.findall(r'\bmma.sync[\w.]+',ptx),'ldmatrix':re.findall(r'\bldmatrix[\w.]+',ptx),'fma_count':len(re.findall(r'\bfma.rn.f32',ptx)),'tests':[]}
        if args.check:
            dt=torch.float16 if dtype=='fp16' else torch.float32
            for m,n,k in [(32,bn,32),(17,19,23),(1,1,1),(32,bn,0),(0,19,32)]:
                for seed in [7,23]:
                    torch.manual_seed(seed)
                    a=torch.randint(-3,4,(32,32),device='cuda').to(dt);logical_b=torch.randint(-3,4,(32,bn),device='cuda').to(dt)
                    b=logical_b.T.contiguous() if trans else logical_b
                    bias=torch.arange(bn,device='cuda',dtype=torch.float32)-bn//2
                    out=torch.full((32*bn+16,),-777.,device='cuda',dtype=torch.float32)
                    kernel[(1,1,1)](a,b,bias,out,m,n,k);torch.cuda.synchronize()
                    expected=torch.full((32,bn),-777.,device='cuda',dtype=torch.float64)
                    value=a[:m,:k].double()@logical_b[:k,:n].double()
                    if ep:value=torch.relu(2.0*value+bias[:n].double())
                    expected[:m,:n]=value
                    torch.testing.assert_close(out[:32*bn].reshape(32,bn).double(),expected,atol=0,rtol=0)
                    assert bool((out[32*bn:]==-777).all())
                    row['tests'].append({'M':m,'N':n,'K':k,'seed':seed,'exact':True,'guard_ok':True})
        report['cases'][name]=row
        print(name,'shared',row['shared_bytes'],'mma',len(row['mma']),'ldmatrix',row['ldmatrix'],'fma',row['fma_count'],flush=True)
    if args.check:report['device']=torch.cuda.get_device_name()
    (args.out/'report.json').write_text(json.dumps(report,indent=2)+'\n')
if __name__=='__main__':main()
