"""Fixed-layout sum trees: finite cancellation, precision and special values."""
import argparse
import json
import math
import os
from pathlib import Path

import triton
from triton.backends.compiler import GPUTarget
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language import BlockedLayout
from triton.experimental.gluon._runtime import GluonASTSource

HERE = Path(__file__).resolve().parent


def save_ir(folder, kernel):
    from triton._C.libtriton import ir, nvidia
    for ext in ['ttgir', 'llir', 'ptx']:
        (folder / f'kernel.{ext}').write_text(kernel.asm[ext])
    context = ir.context()
    ir.load_dialects(context)
    nvidia.load_dialects(context)
    module = ir.parse_mlir_module(str((folder / 'kernel.ttgir').resolve()), context)
    module.context = context
    (folder / 'clean.mlir').write_text(module.str_nodebug())


@gluon.jit
def sum_values(x, out, n, LAYOUT: gl.constexpr, ACC: gl.constexpr):
    i = gl.arange(0, 128, layout=LAYOUT)
    v = gl.load(x + i, i < n, other=0).to(ACC)
    s = gl.sum(v, 0)
    gl.store(out, s)


@gluon.jit
def maximum_values(x, out, n, OTHER: gl.constexpr):
    i = gl.arange(0, 128, layout=BlockedLayout([1], [32], [4], [0]))
    v = gl.load(x + i, i < n, other=OTHER)
    s = gl.max(v, 0)
    gl.store(out, s)


def encode(v):
    if math.isnan(v): return 'nan'
    if math.isinf(v): return '+inf' if v > 0 else '-inf'
    return v


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', type=Path, default=HERE.parent/'results/reduction_numerics')
    ap.add_argument('--check', action='store_true')
    ap.add_argument('--large', type=float, default=1e8)
    args = ap.parse_args(); args.out.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault('TRITON_CACHE_DIR',str(HERE.parent/'.cache/reduction_numerics'))
    assert triton.__version__ == '3.8.0'
    report={'triton':triton.__version__,'commit':'c01b6774b1865984607d89d89d3a10833de92037','target':'sm_89','gpu':args.check,'large':args.large,'cases':{}}
    for size in [1,4]:
        for acc,name in [(gl.float32,'fp32'),(gl.float64,'fp64')]:
            case=f'spt{size}_{name}'; folder=args.out/case;folder.mkdir(exist_ok=True)
            layout=BlockedLayout([size],[32],[4],[0])
            source=GluonASTSource(sum_values,{'x':'*fp32','out':'*fp64','n':'i32','LAYOUT':'constexpr','ACC':'constexpr'},constexprs={'LAYOUT':layout,'ACC':acc})
            kernel=triton.compile(source,target=GPUTarget('cuda',89,32),options={'num_warps':4,'enable_fp_fusion':False})
            save_ir(folder, kernel)
            tests=[]
            if args.check:
                import torch
                vectors={
                    'cancellation':[args.large,1.,-args.large,1.]+[0.]*124,
                    'tail_negative':[-float(i+1) for i in range(117)],
                    'small_increments':[args.large]+[1.]*127,
                    'empty':[],
                    'positive_inf':[1.,float('inf'),2.],
                    'opposite_infinities':[float('inf'),-float('inf')],
                    'nan':[1.,float('nan'),2.],
                }
                for label,values in vectors.items():
                    x=torch.tensor(values,device='cuda',dtype=torch.float32);out=torch.empty((),device='cuda',dtype=torch.float64)
                    # Reference starts from the actual rounded FP32 inputs.
                    actual=x.cpu().tolist()
                    reference=math.fsum(actual) if all(math.isfinite(v) for v in actual) else None
                    outputs=[];bits=[]
                    for _ in range(20):
                        kernel[(1,1,1)](x,out,len(values));torch.cuda.synchronize()
                        outputs.append(float(out.item()));bits.append(int(out.view(torch.int64).item()))
                    v=outputs[0]
                    if label in ['nan','opposite_infinities']:assert math.isnan(v)
                    elif label=='positive_inf':assert v==float('inf')
                    elif name=='fp64':assert v==reference
                    elif label in ['empty','tail_negative']:assert v==reference
                    tests.append({'input':label,'n':len(values),'result':encode(v),'reference':reference,'absolute_error':abs(v-reference) if reference is not None else None,'distinct_bits_in_20_runs':len(set(bits))})
                (folder/'tests.json').write_text(json.dumps(tests,indent=2,allow_nan=False)+'\n')
            report['cases'][case]={'shared_bytes':kernel.metadata.shared,'tests':tests}
            print(case,report['cases'][case])
    maxima=[]
    for fill,tag in [(float('-inf'),'neginf'),(0.,'zero')]:
        src=GluonASTSource(maximum_values,{'x':'*fp32','out':'*fp32','n':'i32','OTHER':'constexpr'},constexprs={'OTHER':fill})
        k=triton.compile(src,target=GPUTarget('cuda',89,32),options={'num_warps':4})
        folder=args.out/f'max_{tag}';folder.mkdir(exist_ok=True)
        save_ir(folder, k)
        if args.check:
            for values in [[-3.,-2.,-8.],[]]:
                x=torch.tensor(values,device='cuda');out=torch.empty((),device='cuda')
                k[(1,1,1)](x,out,len(values));torch.cuda.synchronize()
                result=float(out.item());expected=max(values,default=float('-inf')) if tag=='neginf' else 0.
                assert result==expected;maxima.append({'padding':tag,'n':len(values),'result':encode(result)})
    report['maximum_tests']=maxima
    if args.check:report['device']=torch.cuda.get_device_name()
    (args.out/'report.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':main()
