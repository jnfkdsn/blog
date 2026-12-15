"""Compile actual shape/type decisions and expected semantic rejections."""
import argparse,hashlib,json,os
from pathlib import Path
import triton
import triton.language as tl
from triton.compiler import ASTSource
from triton.backends.compiler import GPUTarget

HERE=Path(__file__).resolve().parent

@triton.jit
def broadcast_grid(out, stride):
    row=tl.arange(0,4)[:,None]
    col=tl.arange(0,8)[None,:]
    offset=row*stride+col
    tl.store(out+row*8+col,offset)

@triton.jit
def add_values(x,y,out):
    i=tl.arange(0,8)
    v=tl.load(x+i)+tl.load(y+i)
    tl.store(out+i,v)

@triton.jit
def half_div(x,y,out):
    i=tl.arange(0,8)
    v=tl.load(x+i)/tl.load(y+i)
    tl.store(out+i,v)

@triton.jit
def literal_add(x,out):
    i=tl.arange(0,8)
    v=tl.load(x+i)+1
    tl.store(out+i,v)

@triton.jit
def sum_values(x,out,HALF:tl.constexpr):
    v=tl.load(x+tl.arange(0,8))
    if HALF:
        s=tl.sum(v,0,dtype=tl.float16)
    else:
        s=tl.sum(v,0)
    tl.store(out,s)

@triton.jit
def sum_fp32(x,out):
    v=tl.load(x+tl.arange(0,8)).to(tl.float32)
    tl.store(out,tl.sum(v,0))

@triton.jit
def division(x,out):
    v=tl.load(x)
    c:tl.constexpr=-7//3
    tl.store(out,c)
    tl.store(out+1,v//3)

@triton.jit
def invalid_broadcast(out):
    v=tl.arange(0,4)+tl.arange(0,8)
    tl.store(out+tl.arange(0,8),v)

@triton.jit
def invalid_range(out):
    v=tl.arange(0,6)
    tl.store(out+v,v)

@triton.jit
def runtime_range(out,n):
    v=tl.arange(0,n)
    tl.store(out+v,v)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,default=HERE.parent/'runs/value_semantics')
    p.add_argument('--check',action='store_true')
    args=p.parse_args();args.output.mkdir(parents=True,exist_ok=True)
    if triton.__version__!='3.8.0':raise RuntimeError('Use Triton3.8.0')
    os.environ['TRITON_CACHE_DIR']=str((args.output/'.cache').resolve())
    cases=[('broadcast',broadcast_grid,{'out':'*i32','stride':'i32'},{}),
           ('i32_f16',add_values,{'x':'*i32','y':'*fp16','out':'*fp32'},{}),
           ('f16_bf16',add_values,{'x':'*fp16','y':'*bf16','out':'*fp32'},{}),
           ('i32_u32',add_values,{'x':'*i32','y':'*u32','out':'*u32'},{}),
           ('f16_div',half_div,{'x':'*fp16','y':'*fp16','out':'*fp32'},{}),
           ('literal',literal_add,{'x':'*fp16','out':'*fp16'},{}),
           ('sum_default',sum_values,{'x':'*fp16','out':'*fp32','HALF':'constexpr'},{'HALF':False}),
           ('sum_half',sum_values,{'x':'*fp16','out':'*fp32','HALF':'constexpr'},{'HALF':True}),
           ('sum_fp32',sum_fp32,{'x':'*fp16','out':'*fp32'},{}),
           ('division',division,{'x':'*i32','out':'*i32'},{}),
           ('invalid_broadcast',invalid_broadcast,{'out':'*i32'},{}),
           ('invalid_range',invalid_range,{'out':'*i32'},{}),
           ('runtime_range',runtime_range,{'out':'*i32','n':'i32'},{})]
    rows=[];compiled={}
    for name,fn,sig,const in cases:
        folder=args.output/name;folder.mkdir(exist_ok=True)
        expect_error=name.startswith('invalid') or name=='runtime_range'
        try:
            kernel=triton.compile(ASTSource(fn,sig,constexprs=const),target=GPUTarget('cuda',89,32),options={'num_warps':4})
        except Exception as exc:
            if not expect_error:raise
            messages=[];curr=exc
            while curr is not None:
                messages.append(str(curr));curr=curr.__cause__
            (folder/'error.txt').write_text('\n'.join(messages)+'\n')
            rows.append({'case':name,'rejected':True,'diagnostic':messages[-1]})
            continue
        if expect_error:raise AssertionError(name+' should have been rejected')
        compiled[name]=kernel
        for ext in ['ttir','ttgir','llir','ptx']:
            text=kernel.asm[ext]
            if ext in ['ttir','ttgir']:
                from triton._C.libtriton import ir,nvidia
                ctx=ir.context();ir.load_dialects(ctx);nvidia.load_dialects(ctx)
                tmp=folder/'with_locations.mlir';tmp.write_text(text)
                text=ir.parse_mlir_module(str(tmp.resolve()),ctx).str_nodebug();tmp.unlink()
            (folder/f'kernel.{ext}.txt').write_text(text+'\n')
        rows.append({'case':name,'signature':sig,'constexprs':const,'rejected':False})
    checks=[]
    if args.check:
        import torch
        if not torch.cuda.is_available() or torch.cuda.get_device_capability()!=(8,9):raise RuntimeError('sm_89 required')
        x=torch.full((8,),10000.,dtype=torch.float16,device='cuda')
        for name in ['sum_default','sum_half','sum_fp32']:
            out=torch.empty(1,device='cuda')
            compiled[name][(1,1,1)](x,out)
            expected=80000. if name=='sum_fp32' else float('inf')
            assert out.item()==expected,(name,out)
            checks.append({'case':name,'input':[10000.]*8,'output':str(out.item())})
        x=torch.tensor([-7],dtype=torch.int32,device='cuda');out=torch.empty(2,dtype=torch.int32,device='cuda')
        compiled['division'][(1,1,1)](x,out);assert out.tolist()==[-3,-2]
        checks.append({'case':'division','input':-7,'output':out.tolist()})
    record={'triton':triton.__version__,'commit':'c01b6774b1865984607d89d89d3a10833de92037','target':'sm_89','device_execution':args.check,'device_checks':checks,'observer_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'cases':rows}
    (args.output/'report.json').write_text(json.dumps(record,indent=2)+'\n');print(json.dumps(record,indent=2))

if __name__=='__main__':main()
