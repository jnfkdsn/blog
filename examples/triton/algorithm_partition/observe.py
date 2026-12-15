"""Compare whole-row, looped, and two-kernel sum organization."""
import argparse,hashlib,json,os
from pathlib import Path
import triton
import triton.language as tl
from triton.compiler import ASTSource
from triton.backends.compiler import GPUTarget
HERE=Path(__file__).resolve().parent

@triton.jit
def whole(x,out,N,BLOCK:tl.constexpr):
    i=tl.arange(0,BLOCK)
    v=tl.load(x+i,i<N,other=0.)
    tl.store(out,tl.sum(v,0))

@triton.jit
def looped(x,out,N,BLOCK:tl.constexpr):
    lane=tl.arange(0,BLOCK)
    acc=tl.full((BLOCK,),0,tl.float32)
    for start in range(0,N,BLOCK):
        i=start+lane
        acc+=tl.load(x+i,i<N,other=0.)
    tl.store(out,tl.sum(acc,0))

@triton.jit
def partial(x,parts,N,BLOCK:tl.constexpr):
    p=tl.program_id(0)
    i=p*BLOCK+tl.arange(0,BLOCK)
    v=tl.load(x+i,i<N,other=0.)
    tl.store(parts+p,tl.sum(v,0))

@triton.jit
def merge(parts,out,P,BLOCK:tl.constexpr):
    i=tl.arange(0,BLOCK)
    v=tl.load(parts+i,i<P,other=0.)
    tl.store(out,tl.sum(v,0))


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,default=HERE.parent/'runs/algorithm_partition');p.add_argument('--check',action='store_true')
    args=p.parse_args();args.output.mkdir(parents=True,exist_ok=True)
    if triton.__version__!='3.8.0':raise RuntimeError('Use Triton3.8.0')
    os.environ['TRITON_CACHE_DIR']=str((args.output/'.cache').resolve())
    cases=[('whole32',whole,{'x':'*fp32','out':'*fp32','N':'i32','BLOCK':'constexpr'},32),
           ('loop8',looped,{'x':'*fp32','out':'*fp32','N':'i32','BLOCK':'constexpr'},8),
           ('partial8',partial,{'x':'*fp32','parts':'*fp32','N':'i32','BLOCK':'constexpr'},8),
           ('merge4',merge,{'parts':'*fp32','out':'*fp32','P':'i32','BLOCK':'constexpr'},4)]
    records=[]
    for name,fn,sig,b in cases:
        k=triton.compile(ASTSource(fn,sig,constexprs={'BLOCK':b}),target=GPUTarget('cuda',89,32),options={'num_warps':4,'num_stages':1})
        folder=args.output/name;folder.mkdir(exist_ok=True)
        for stage in ['ttir','ttgir','llir','ptx']:(folder/f'kernel.{stage}.txt').write_text(k.asm[stage])
        records.append({'case':name,'block':b,'shared_bytes':k.metadata.shared})
    checks=[]
    if args.check:
        import torch
        if not torch.cuda.is_available() or torch.cuda.get_device_capability()!=(8,9):raise RuntimeError('sm_89 required')
        for n in [1,17,1000]:
            x=torch.arange(n,device='cuda',dtype=torch.float32)%17;out=torch.empty(3,device='cuda')
            whole[(1,)](x,out,n,BLOCK=triton.next_power_of_2(n),num_warps=4)
            looped[(1,)](x,out[1:],n,BLOCK=8,num_warps=4,num_stages=1)
            count=triton.cdiv(n,8);parts=torch.empty(count,device='cuda')
            partial[(count,)](x,parts,n,BLOCK=8,num_warps=4)
            merge[(1,)](parts,out[2:],count,BLOCK=triton.next_power_of_2(count),num_warps=4)
            torch.testing.assert_close(out,torch.full_like(out,x.sum().item()))
            expected=[x[i*8:min((i+1)*8,n)].sum().item() for i in range(count)]
            assert parts.tolist()==expected
            checks.append({'n':n,'reference':x.sum().item(),'outputs':out.tolist(),'partial_values':parts.tolist(),'partial_count':count})
        x=torch.ones(1000,device='cuda');out=torch.empty(1,device='cuda')
        whole[(1,)](x,out,1000,BLOCK=512,num_warps=4)
        assert out.item()==512.
        checks.append({'candidate':'BLOCK512_without_loop','n':1000,'actual':out.item(),'required':1000.,'task_correct':False})
    report={'triton':triton.__version__,'commit':'c01b6774b1865984607d89d89d3a10833de92037','target':'sm_89','compiled':records,'device_checks':checks,'performance_measured':False,'observer_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    (args.output/'report.json').write_text(json.dumps(report,indent=2)+'\n');print('offline',len(records),'device checks',len(checks))
if __name__=='__main__':main()
