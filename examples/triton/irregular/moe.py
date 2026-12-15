"""MoE semantics: selected-logit softmax, SwiGLU experts, two references."""
import argparse
import json
from pathlib import Path

import torch
from model import swiglu


def route(x, router, k):
    logits = x @ router
    selected, ids = torch.topk(logits, k, dim=-1)
    weights = selected.softmax(dim=-1)
    return ids, weights, logits


def token_reference(x, ids, weights, gate, up, down):
    if x.shape[0] == 0:
        return x.clone()
    result = []
    for t in range(x.shape[0]):
        terms = [weights[t,s] * swiglu(x[t], gate[e], up[e], down[e])
                 for s in range(ids.shape[1]) for e in [int(ids[t,s])]]
        result.append(torch.stack(terms).sum(0))
    return torch.stack(result)


def grouped_reference(x, ids, weights, gate, up, down):
    out = torch.zeros_like(x)
    for e in range(gate.shape[0]):
        token, slot = torch.where(ids == e)
        values = swiglu(x[token], gate[e], up[e], down[e])
        out = out.index_add(0, token, values * weights[token, slot, None])
    return out


def make_weights(e, d, f, device='cpu', dtype=torch.float64, seed=23):
    g = torch.Generator(device=device).manual_seed(seed)
    shapes = ((e,d,f),(e,d,f),(e,f,d))
    return tuple(torch.randn(s, generator=g, device=device, dtype=dtype) / (s[-2] ** .5)
                 for s in shapes)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, default=Path(__file__).resolve().parents[1] / 'runs/irregular/moe.json')
    args = parser.parse_args()
    torch.manual_seed(23)
    torch.set_num_threads(1)
    ids = torch.tensor([[2,0],[1,2],[2,1],[0,2]])
    alpha = torch.tensor([[.75,.25],[.6,.4],[.2,.8],[.5,.5]], dtype=torch.float64)
    x = torch.randn(4,3,dtype=torch.float64)
    g,u,d = make_weights(4,3,5)
    a = token_reference(x,ids,alpha,g,u,d)
    b = grouped_reference(x,ids,alpha,g,u,d)
    torch.testing.assert_close(a,b,rtol=1e-12,atol=1e-12)
    counts = torch.bincount(ids.flatten(),minlength=4)
    # Independent graphs check input, router and all expert parameter gradients.
    params = [torch.randn(5,4,dtype=torch.float64),torch.randn(4,4,dtype=torch.float64),
              *make_weights(4,4,6)]
    derivatives, losses, route_ids = [], [], []
    for fn in (token_reference,grouped_reference):
        xx,rr,gg,uu,dd = [p.clone().requires_grad_() for p in params]
        ii,ww,ll = route(xx,rr,2)
        full = ll.softmax(-1).gather(1,ii)
        torch.testing.assert_close(ww,full/full.sum(-1,keepdim=True))
        y = fn(xx,ii,ww,gg,uu,dd)
        loss = y.square().sum()
        derivatives.append(torch.autograd.grad(loss,(xx,rr,gg,uu,dd)))
        losses.append(loss.item())
        route_ids.append(ii)
    errors=[]
    for p,q in zip(*derivatives):
        torch.testing.assert_close(p,q,rtol=1e-10,atol=1e-10)
        errors.append((p-q).abs().max().item())
    report=dict(torch=torch.__version__,device='cpu',dtype='float64',
                ids=ids.tolist(),weights=alpha.tolist(),counts=counts.tolist(),
                token_vs_group_max_error=(a-b).abs().max().item(),
                example_output=a.tolist(),gradient_max_errors=dict(zip(['x','router','gate','up','down'],errors)),
                gradient_scope='same top-k set; selection has no ties',
                selected_softmax_equals_renormalized_full=True,
                expert_parameter_count=4*3*3*5,active_expert_parameters_per_token=2*3*3*5)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))


if __name__=='__main__':
    main()
