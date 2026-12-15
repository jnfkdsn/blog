"""Block-CSR (BSR) SpMM reference and Triton row-block implementation."""
import argparse
import json
from pathlib import Path
import torch
import triton as tr
import triton.language as tl
from observe_indirect import save_kernel


@tr.jit
def spmm(Values,Rowptr,Columns,B,C,M:tl.constexpr,N:tl.constexpr,
         BM:tl.constexpr,BK:tl.constexpr,BN:tl.constexpr):
    block_row=tl.program_id(0)
    nc=tl.program_id(1)*BN+tl.arange(0,BN)
    mr=block_row*BM+tl.arange(0,BM)
    k=tl.arange(0,BK)
    begin=tl.load(Rowptr+block_row); end=tl.load(Rowptr+block_row+1)
    acc=tl.zeros((BM,BN),tl.float32)
    for p in range(begin,end):
        col=tl.load(Columns+p)
        av=tl.load(Values+p*BM*BK+tl.arange(0,BM)[:,None]*BK+k[None,:],mr[:,None]<M,other=0)
        bv=tl.load(B+(col*BK+k[:,None])*N+nc[None,:],nc[None,:]<N,other=0)
        acc+=tl.dot(av,bv)
    tl.store(C+mr[:,None]*N+nc[None,:],acc,(mr[:,None]<M)&(nc[None,:]<N))


def bsr_dense(values,rowptr,columns,m,k):
    bm,bk=values.shape[1:]
    dense=torch.zeros(((m+bm-1)//bm*bm,k),dtype=values.dtype,device=values.device)
    for r in range(len(rowptr)-1):
        for p in range(int(rowptr[r]),int(rowptr[r+1])):
            c=int(columns[p]); dense[r*bm:(r+1)*bm,c*bk:(c+1)*bk]+=values[p]
    return dense[:m]


def moe_block_identity():
    # Independent demonstration of dense-to-sparse projection then sparse-to-dense.
    torch.manual_seed(19)
    t,e,d,f=5,3,4,6
    assignment_expert=torch.tensor([0,0,1,2,2])
    x=torch.randn(t,d,dtype=torch.float64)
    wg=torch.randn(e,d,f,dtype=torch.float64); wu=torch.randn_like(wg); wd=torch.randn(e,f,d,dtype=torch.float64)
    mask=(assignment_expert[:,None]==torch.arange(e)[None,:]).repeat_interleave(f,dim=1)
    g=(x@torch.cat(list(wg),dim=1))*mask
    u=(x@torch.cat(list(wu),dim=1))*mask
    z=torch.nn.functional.silu(g)*u
    result=z@torch.cat(list(wd),dim=0)
    expected=torch.stack([(torch.nn.functional.silu(x[r]@wg[ee])*(x[r]@wu[ee]))@wd[ee]
                          for r,ee in enumerate(assignment_expert)])
    torch.testing.assert_close(result,expected,atol=1e-12,rtol=1e-12)
    return dict(assignments=assignment_expert.tolist(),wide_intermediate_shape=list(z.shape),
                structural_slots=int(mask.sum()),dense_slots=mask.numel(),max_error=(result-expected).abs().max().item())


def main():
    p=argparse.ArgumentParser(); p.add_argument('--output',type=Path,default=Path(__file__).resolve().parents[1]/'runs/irregular/sparse')
    p.add_argument('--cpu-only',action='store_true'); a=p.parse_args(); a.output.mkdir(parents=True,exist_ok=True)
    torch.manual_seed(31); report=dict(torch=torch.__version__,triton=tr.__version__,moe_identity=moe_block_identity(),cases=[])
    if not a.cpu_only:
        report['device']=torch.cuda.get_device_name(0)
        patterns=[([0,2,2,4],[0,3,1,2]),([0,0,0,0],[]),([0,4,4,5],[0,1,2,3,2])]
        for pi,(rp,ci) in enumerate(patterns):
            for m,n in ((48,37),(34,64)):
                vals=torch.randn(len(ci),16,16,device='cuda',dtype=torch.float16)/4
                rowptr=torch.tensor(rp,device='cuda',dtype=torch.int32); cols=torch.tensor(ci,device='cuda',dtype=torch.int32)
                b=torch.randn(64,n,device='cuda',dtype=torch.float16)/8
                dense=bsr_dense(vals,rowptr,cols,m,64)
                backing=torch.full((m*n+32,),-999.,device='cuda',dtype=torch.float32); out=backing[:m*n].reshape(m,n)
                compiled=spmm[(tr.cdiv(m,16),tr.cdiv(n,32))](vals,rowptr,cols,b,out,m,n,16,16,32)
                expected=dense.float()@b.float()
                torch.testing.assert_close(out,expected,atol=1e-5,rtol=1e-4)
                assert torch.all(backing[m*n:]==-999.)
                report['cases'].append(dict(rowptr=rp,columns=ci,m=m,n=n,max_error=(out-expected).abs().max().item(),
                                            valid_block_rows=tr.cdiv(m,16),nnz_blocks=len(ci)))
                if pi==0 and m==48: report['kernel']=save_kernel(compiled,a.output/'kernel',None)
    report['storage_example']=dict(dense_fp16_bytes=48*64*2,bsr_fp16_bytes=4*16*16*2+4*4+4*4,
                                  sparse_matmul_flops=2*4*16*16*37,dense_matmul_flops=2*48*64*37)
    (a.output/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k!='kernel'},indent=2))


if __name__=='__main__': main()
