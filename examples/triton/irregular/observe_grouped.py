"""Tail/empty/metadata tests and fixed-input grouped GEMM comparison."""
import argparse
import hashlib
import json
from pathlib import Path
import torch
import triton
from grouped import launch,task_map
from bench import alternating
from observe_indirect import save_kernel


def main():
    p=argparse.ArgumentParser(); p.add_argument('--output',type=Path,default=Path(__file__).resolve().parents[1]/'runs/irregular/grouped')
    args=p.parse_args(); args.output.mkdir(parents=True,exist_ok=True)
    torch.manual_seed(11); cases=[]; hashes=[]
    for counts,k,n in [([0,3,17],37,45),([7,0,13],37,45),([1,0,0],32,64),([0,0,0],32,32),([31,32,33],64,80)]:
        off=torch.tensor([0]+list(torch.tensor(counts).cumsum(0).tolist()),device='cuda',dtype=torch.int32)
        total=sum(counts); e=len(counts)
        a=torch.randn(total,k,device='cuda',dtype=torch.float16)/k**.5
        w=torch.randn(e,k,n,device='cuda',dtype=torch.float16)/k**.5
        pids=torch.arange(total,device='cuda',dtype=torch.int32)
        reference=torch.cat([a[sum(counts[:i]):sum(counts[:i+1])].float()@w[i].float() for i in range(e)])
        for workers in (1,4,24):
            backing=torch.full((total*n+32,),-999.,device='cuda',dtype=torch.float16)
            out=backing[:total*n].view(total,n)
            compiled=launch(a,w,out,off,pids,workers=workers)
            torch.testing.assert_close(out.float(),reference,atol=.001,rtol=.004)
            assert torch.all(backing[total*n:]==-999.)
            tasks=task_map(counts,n)
            covered=sorted(q for worker in range(workers) for q in range(worker,len(tasks),workers))
            assert covered==list(range(len(tasks)))
            cases.append(dict(counts=counts,k=k,n=n,workers=workers,tasks=len(tasks),
                              max_error=(out.float()-reference).abs().max().item() if total else 0))
            if workers==24 and k==37:
                hashes.append(hashlib.sha256(compiled.asm['ptx'].encode()).hexdigest())
                if counts==[0,3,17]: save_kernel(compiled,args.output/'tail_kernel',None)
    # Same values through indirect input and explicit pack.
    counts=[5,2,9]; off=torch.tensor([0,5,7,16],device='cuda',dtype=torch.int32)
    x=torch.randn(8,64,device='cuda',dtype=torch.float16); perm=torch.randperm(16,device='cuda').int()
    packed=x[perm.long()//2]; w=torch.randn(3,64,48,device='cuda',dtype=torch.float16)/8
    aout=torch.empty(16,48,device='cuda',dtype=torch.float16); bout=torch.empty_like(aout)
    launch(packed,w,aout,off,perm); launch(x,w,bout,off,perm,gather=True,topk=2)
    torch.testing.assert_close(aout,bout,atol=0,rtol=0)
    # Fixed metadata; each API writes a preallocated result. No routing cost included.
    counts=[64]*8; k,n=128,256
    a=torch.randn(sum(counts),k,device='cuda',dtype=torch.float16)/k**.5
    w=torch.randn(8,k,n,device='cuda',dtype=torch.float16)/k**.5
    off=torch.arange(0,513,64,device='cuda',dtype=torch.int32); perm=torch.arange(512,device='cuda',dtype=torch.int32)
    outputs={name:torch.empty(512,n,device='cuda',dtype=torch.float16) for name in ['torch_loop','workers8','workers24','workers48']}
    def torch_loop():
        for e in range(8): torch.mm(a[e*64:(e+1)*64],w[e],out=outputs['torch_loop'][e*64:(e+1)*64])
    funcs={'torch_loop':torch_loop}
    for workers in (8,24,48):
        name=f'workers{workers}'
        funcs[name]=lambda workers=workers,name=name: launch(a,w,outputs[name],off,perm,workers=workers,bm=32,bn=64)
    for fn in funcs.values(): fn()
    for name,y in outputs.items(): torch.testing.assert_close(y,outputs['torch_loop'],atol=.001,rtol=.004)
    timing=alternating(funcs)
    report=dict(torch=torch.__version__,triton=triton.__version__,device=torch.cuda.get_device_name(0),cases=cases,
                metadata_change_same_ptx=(hashes[0]==hashes[1]),indirect_equals_packed=True,
                timing_shape=dict(counts=counts,k=k,n=n,bm=32,bn=64,bk=32),timing=timing)
    (args.output/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(dict(cases=len(cases),metadata_change_same_ptx=report['metadata_change_same_ptx'],timing=timing),indent=2))


if __name__=='__main__': main()
