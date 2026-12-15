"""Check GPU assignment identities, packing and combine against CPU invariants."""
import argparse
import json
from pathlib import Path
import torch
import triton
from dispatch_kernels import Dispatch
from routing import build_plan,check_plan,combine


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--output',type=Path,default=Path(__file__).resolve().parents[1]/'runs/irregular/dispatch_gpu.json')
    a=p.parse_args(); torch.manual_seed(43)
    rows=[]
    for t,e,k,d in [(0,4,2,7),(1,4,2,7),(4,4,2,3),(17,5,3,37),(257,8,2,64)]:
        for skew in (False,True):
            ids=torch.rand(t,e).topk(k,dim=-1).indices
            if skew: ids[:]=torch.arange(k)
            ids=ids.to('cuda',torch.int32)
            x=torch.randn(t,d,device='cuda',dtype=torch.float32)
            alpha=torch.rand(t,k,device='cuda'); alpha=alpha/alpha.sum(-1,keepdim=True)
            state=Dispatch(t,d,k,e,dtype=torch.float32)
            state.metadata(ids); packed=state.pack(x)
            plan=(state.counts.long(),state.offsets.long(),state.permutation.long(),state.inverse.long())
            check_plan(ids,e,plan)
            torch.testing.assert_close(packed,x[plan[2]//k],rtol=0,atol=0)
            # Unique assignment values make accidentally merging route slots observable.
            z=torch.randn(t*k,d,device='cuda')
            expected=combine(z,plan[3],alpha)
            actual=state.combine(z,alpha)
            torch.testing.assert_close(actual,expected,rtol=1e-6,atol=1e-6)
            rows.append(dict(t=t,e=e,k=k,d=d,skew=skew,counts=state.counts.cpu().tolist(),
                             max_error=(actual-expected).abs().max().item() if t else 0))
    report=dict(torch=torch.__version__,triton=triton.__version__,device=torch.cuda.get_device_name(0),cases=rows,
                order='atomic reservation: within-expert order not fixed',timing=False)
    a.output.parent.mkdir(parents=True,exist_ok=True); a.output.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))


if __name__=='__main__': main()
