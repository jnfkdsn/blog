"""Compile selected course kernels or compare their numerical outputs."""
import argparse
import hashlib
import json
from pathlib import Path
import triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource
from kernels import softmax_rows, matmul_tiles, attention_rows

BASE = Path(__file__).resolve().parents[1]


def compile_all():
    out = BASE / 'runs/course'
    cases = [
        ('softmax', softmax_rows, {'X':'*fp32','Y':'*fp32','N':'i32','BLOCK':'constexpr'}, {'BLOCK':128}, 4, 1),
        ('gemm', matmul_tiles, {'A':'*fp16','B':'*fp16','C':'*fp32','M':'i32','N':'i32','K':'i32','BM':'constexpr','BN':'constexpr','BK':'constexpr'}, {'BM':16,'BN':32,'BK':32}, 4, 3),
        ('attention', attention_rows, {'Q':'*fp32','K':'*fp32','V':'*fp32','O':'*fp32','S':'i32','D':'constexpr','BK':'constexpr','CAUSAL':'constexpr'}, {'D':32,'BK':32,'CAUSAL':True}, 4, 1),
    ]
    result = []
    for name, fn, sig, constants, warps, stages in cases:
        compiled = triton.compile(ASTSource(fn, sig, constexprs=constants),
            target=GPUTarget('cuda',89,32), options={'num_warps':warps,'num_stages':stages})
        folder = out / name
        folder.mkdir(parents=True, exist_ok=True)
        hashes = {}
        for ext in ['ttir','ttgir','llir','ptx','cubin']:
            val = compiled.asm[ext]
            data = val if isinstance(val,bytes) else val.encode()
            (folder / ('kernel.'+ext)).write_bytes(data)
            hashes[ext] = hashlib.sha256(data).hexdigest()
        ptx = compiled.asm['ptx']
        row = dict(case=name,triton=triton.__version__,target='sm_89',constants=constants,
                   warps=warps,stages=stages,shared_bytes=compiled.metadata.shared,
                   has_mma='mma.sync' in ptx,has_shuffle='shfl.sync' in ptx,
                   has_async_copy='cp.async' in ptx,sha256=hashes)
        result.append(row)
        print(json.dumps(row,ensure_ascii=False))
    (out / 'compile_summary.json').write_text(json.dumps(result,indent=2)+'\n')


def check(device):
    import torch
    torch.manual_seed(7)
    results = []
    for n in [1,5,65,127]:
        x = torch.randn((3,n),device=device)*4
        y = torch.empty_like(x)
        softmax_rows[(3,)](x,y,n,triton.next_power_of_2(n))
        ref = torch.softmax(x.double(),1).float()
        torch.testing.assert_close(y,ref,atol=2e-6,rtol=2e-5)
        results.append(dict(case='softmax',shape=list(x.shape),max_abs=float((y-ref).abs().max())))
    for m,n,k in [(16,32,32),(17,33,65)]:
        a=torch.randn((m,k),device=device).half()
        b=torch.randn((k,n),device=device).half()
        c=torch.empty((m,n),device=device)
        matmul_tiles[(triton.cdiv(m,16),triton.cdiv(n,32))](a,b,c,m,n,k,16,32,32)
        ref=a.double()@b.double()
        torch.testing.assert_close(c.double(),ref,atol=5e-4,rtol=2e-4)
        results.append(dict(case='gemm',shape=[m,n,k],max_abs=float((c-ref).abs().max())))
    for s in [1,7,35]:
        q,k,v=[torch.randn((s,32),device=device) for _ in range(3)]
        for causal in [False,True]:
            out=torch.empty_like(q)
            attention_rows[(s,)](q,k,v,out,s,32,32,causal)
            scores=q.double()@k.double().T/(32**0.5)
            if causal: scores.masked_fill_(torch.ones_like(scores,dtype=torch.bool).triu(1),float('-inf'))
            ref=torch.softmax(scores,1)@v.double()
            torch.testing.assert_close(out.double(),ref,atol=5e-6,rtol=5e-5)
            results.append(dict(case='attention',shape=[s,32],causal=causal,max_abs=float((out-ref).abs().max())))
    report=dict(device=device,triton=triton.__version__,torch=torch.__version__,seed=7,results=results)
    if device=='cuda': report['gpu']=torch.cuda.get_device_name()
    out=BASE/'runs/course';out.mkdir(parents=True,exist_ok=True)
    (out/f'numerical_{device}.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    g=p.add_mutually_exclusive_group(required=True)
    g.add_argument('--compile',action='store_true')
    g.add_argument('--check',choices=['cpu','cuda'])
    args=p.parse_args()
    compile_all() if args.compile else check(args.check)
