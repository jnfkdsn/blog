"""GPU correctness + true IR/Coalesce and PTX/SASS for indexing variants."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
import tempfile
import torch
import triton
from indirect import direct,indirect,rows,tile_gather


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


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--output',type=Path,default=Path(__file__).resolve().parents[1]/'runs/irregular/indirect')
    p.add_argument('--triton-opt',type=Path)
    args=p.parse_args(); args.output.mkdir(parents=True,exist_ok=True)
    torch.manual_seed(7)
    n=8192; x=torch.randn(n,device='cuda'); y=torch.empty_like(x)
    cases={}; tests=[]
    k=direct[(triton.cdiv(n,512),)](x,y,n,512)
    torch.testing.assert_close(x,y,rtol=0,atol=0)
    cases['direct']=save_kernel(k,args.output/'direct',args.triton_opt)
    for label,ix in [('identity',torch.arange(n)),('random',torch.randperm(n)),
                     ('stride8',(torch.arange(n)*8)%n),('repeated',torch.zeros(n,dtype=torch.int64))]:
        ix=ix.to('cuda',torch.int32)
        k=indirect[(triton.cdiv(n,512),)](x,ix,y,n,512)
        torch.testing.assert_close(y,x[ix.long()],rtol=0,atol=0)
        tests.append(dict(kind=label,ptx_sha256=hashlib.sha256(k.asm['ptx'].encode()).hexdigest()))
    cases['indirect']=save_kernel(k,args.output/'indirect',args.triton_opt)
    for d in (512,37):
        xx=torch.randn(67,d,device='cuda'); ids=torch.tensor([65,0,65,3,12],device='cuda',dtype=torch.int32)
        yy=torch.empty(5,d,device='cuda')
        k=rows[(5,)](xx,ids,yy,d,triton.next_power_of_2(d))
        torch.testing.assert_close(yy,xx[ids.long()],rtol=0,atol=0)
        cases[f'rows_{d}']=save_kernel(k,args.output/f'rows_{d}',args.triton_opt)
    for b in (32,128):
        xx=torch.randn(b,device='cuda'); ix=torch.randint(b,(b,),device='cuda',dtype=torch.int32); yy=torch.empty_like(xx)
        k=tile_gather[(1,)](xx,ix,yy,b,num_warps=4)
        torch.testing.assert_close(yy,xx[ix.long()],rtol=0,atol=0)
        cases[f'tile_{b}']=save_kernel(k,args.output/f'tile_{b}',args.triton_opt)
    # Nonmultiple one-dimensional output extent.
    ix=torch.randint(n,(519,),device='cuda',dtype=torch.int32)
    guard=torch.full((519+16,),-12345.,device='cuda')
    indirect[(2,)](x,ix,guard,519,512)
    torch.testing.assert_close(guard[:519],x[ix.long()],rtol=0,atol=0)
    assert torch.all(guard[519:]==-12345.)
    report=dict(torch=torch.__version__,triton=triton.__version__,device=torch.cuda.get_device_name(0),
                kernels=cases,index_distributions=tests,tail_guard=True,checks=10,
                pass_scope='TTIR converted to initial TTGIR, then isolated Coalesce; final kernel uses full pipeline',
                timing=False)
    (args.output/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({name:{key:v for key,v in c.items() if key in ('n_regs','shared','ptx_loads','ptx_shared')}
                      for name,c in cases.items()},indent=2))


if __name__=='__main__': main()
