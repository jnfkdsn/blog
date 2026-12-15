"""Assignment permutation, inverse mapping and CPU checks for MoE dispatch."""
import argparse
import json
from pathlib import Path
import torch
from moe import make_weights, token_reference
from model import swiglu


def build_plan(ids, experts):
    if ids.ndim != 2 or ids.dtype not in (torch.int32,torch.int64):
        raise ValueError('ids must be a [T,k] integer tensor')
    if ids.numel() and (int(ids.min())<0 or int(ids.max())>=experts):
        raise ValueError('expert index out of range')
    flat=ids.reshape(-1).to(torch.int64)
    permutation=torch.argsort(flat,stable=True)
    counts=torch.bincount(flat,minlength=experts)
    offsets=torch.cat((counts.new_zeros(1),counts.cumsum(0)))
    inverse=torch.empty_like(permutation)
    inverse[permutation]=torch.arange(flat.numel(),device=ids.device)
    return counts,offsets,permutation,inverse


def pack(x,permutation,k):
    return x[permutation//k]


def combine(z,inverse,weights):
    t,k=weights.shape
    ordered=z[inverse].reshape(t,k,z.shape[-1])
    return (ordered*weights[:,:,None]).sum(1)


def check_plan(ids,experts,plan):
    counts,offsets,p,inv=plan
    a=ids.numel()
    torch.testing.assert_close(torch.sort(p).values,torch.arange(a,device=ids.device))
    torch.testing.assert_close(p[inv],torch.arange(a,device=ids.device))
    assert offsets[0]==0 and offsets[-1]==a
    for e in range(experts):
        lo,hi=int(offsets[e]),int(offsets[e+1])
        assert hi-lo==counts[e]
        assert torch.all(ids.reshape(-1)[p[lo:hi]]==e)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--output',type=Path,default=Path(__file__).resolve().parents[1]/'runs/irregular/routing.json')
    args=p.parse_args()
    ids=torch.tensor([[2,0],[1,2],[2,1],[0,2]])
    weights=torch.tensor([[.75,.25],[.6,.4],[.2,.8],[.5,.5]],dtype=torch.float64)
    plan=build_plan(ids,4); check_plan(ids,4,plan)
    counts,offsets,permutation,inverse=plan
    torch.manual_seed(3)
    x=torch.randn(4,3,dtype=torch.float64); g,u,d=make_weights(4,3,5)
    packed=pack(x,permutation,2)
    pieces=[swiglu(packed[offsets[e]:offsets[e+1]],g[e],u[e],d[e]) for e in range(4)]
    out=combine(torch.cat(pieces),inverse,weights)
    expected=token_reference(x,ids,weights,g,u,d)
    torch.testing.assert_close(out,expected,rtol=1e-12,atol=1e-12)
    cases=0
    for t in (0,1,3,17):
        for e in (1,2,5):
            for k in range(1,min(e,3)+1):
                ii=torch.rand(t,e).topk(k,dim=-1).indices
                check_plan(ii,e,build_plan(ii,e)); cases+=1
    # The convention is keep the first C assignments per expert, without renormalization.
    keep=torch.zeros(ids.numel(),dtype=torch.bool)
    for e in range(4): keep[permutation[offsets[e]:min(int(offsets[e+1]),int(offsets[e])+2)]]=True
    report=dict(torch=torch.__version__,device='cpu',ids=ids.tolist(),counts=counts.tolist(),
                offsets=offsets.tolist(),permutation=permutation.tolist(),inverse=inverse.tolist(),
                packed_token_order=(permutation//2).tolist(),capacity_2_kept_assignments=keep.nonzero().flatten().tolist(),
                max_error=(out-expected).abs().max().item(),plan_cases=cases)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,indent=2)+'\n'); print(json.dumps(report,indent=2))


if __name__=='__main__': main()
