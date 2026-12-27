"""Use the language-models lab's pinned Qwen slices. Two final positions only."""
from importlib import import_module
from pathlib import Path
import json
import sys

import torch
import torch.nn.functional as F
import vllm
fm = import_module("vllm.model_executor.layers.fused_moe.fused_moe")
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"history"))
from timing import device


def evaluate(path, directory):
    sys.path.insert(0,str(path.resolve()))
    from hybrid import select, qwen, route, q_branches
    from weights import load
    from contextlib import redirect_stdout
    tokens,p = load(directory,"q")
    w = select(p,"layers.0.mlp.")
    inputs, shared, skip, target = [],[],[],[]
    for ids in tokens:
        h,x,_ = qwen(ids,p)
        row = x[-1]
        idx,alpha,*_ = route(row,w,'q')
        with redirect_stdout(sys.stderr):
            routed,s = q_branches(row,w,idx.tolist(),alpha)
        inputs.append(row)
        skip.append(h[-1])
        target.append(routed)
        shared.append(s)
    X,H,Y,S = map(torch.stack,(inputs,skip,target,shared))
    ids,alpha,*_ = route(X,w,'q')
    xb = X.cuda().bfloat16()
    # Selection uses all global experts. Only the selected weights are loaded.
    logits = F.linear(xb.float(),w['gate.weight'].cuda())
    top,chosen = logits.softmax(-1).topk(8)
    scores = top/top.sum(-1,keepdim=True)
    assert torch.equal(ids,chosen.cpu()), "BF16 input changed the selected experts"
    global_ids,local = chosen.unique(sorted=True,return_inverse=True)
    chosen_set = global_ids.tolist()
    local = local.int().contiguous()
    def stack(key):
        return torch.stack([w[f'experts.{key}/{i}'] for i in chosen_set]).bfloat16().cuda()
    up,down = stack("gate_up_proj"),stack("down_proj")
    def gpu(key):
        return w["shared_expert."+key+"_proj.weight"].bfloat16().cuda()
    u = F.silu(F.linear(xb,gpu('gate'))) * F.linear(xb,gpu('up'))
    side = F.linear(u,gpu('down')) * F.linear(
        xb.float(),w['shared_expert_gate.weight'].cuda()).sigmoid()
    # Observe two launches, leaving their arguments and function bodies unchanged.
    records, keep = [], []
    original = fm.invoke_fused_moe_kernel
    def observe(*args, **kw):
        keep.append(args[7:10])
        records.append(dict(input=list(args[0].shape), weight=list(args[1].shape),
                            apply=bool(args[10]), divisor=int(args[11]), cfg=args[12]))
        return original(*args, **kw)
    fm.invoke_fused_moe_kernel = observe
    try:
        result = fm.fused_experts(xb,up,down,scores,local).float()
    finally:
        fm.invoke_fused_moe_kernel = original
    assert len(keep)==2 and all(a is b for a,b in zip(*keep))
    order,experts,count = keep[0]
    block = records[0]['cfg']['BLOCK_SIZE_M']
    valid = order[:count.item()].long()
    flat = local.flatten()
    active = valid < flat.numel()
    assert sorted(valid[active].tolist()) == list(range(flat.numel()))
    assert torch.equal(flat[valid[active]],experts.repeat_interleave(block)[:len(valid)][active])
    assert len(valid)==sum(((flat.bincount()+block-1)//block*block).tolist())
    # Perturb only the weight placement. A wrong branch should be visible separately.
    direct,wrong = [],[]
    for t in range(2):
        a = scores[t].view(-1,1)
        def branches(x):
            v,g = torch.bmm(up[local[t]].float(),x.unsqueeze(-1)).chunk(2,1)
            return torch.bmm(down[local[t]].float(),F.silu(v)*g).squeeze(-1)
        row = xb[t].float().expand(8,-1)
        direct.append((a*branches(row)).sum(0))
        wrong.append(branches(row*a).sum(0))
    exact = torch.stack(direct)
    def diff(a,b):
        return ((a.cpu()-b.cpu()).norm(dim=1)/b.cpu().norm(dim=1)).tolist()
    rel = diff(result,exact)
    assert max(rel)<.025
    total = H+side.cpu()+result.cpu()
    return dict(ids=ids.tolist(),weights=scores.tolist(),map=chosen_set,
                max_alpha_delta=(scores.cpu()-alpha).abs().max().item(),calls=records,
                extent=len(order),used=len(valid),order=valid.tolist(),block_experts=experts[:len(valid)//block].tolist(),
                routed_vs_same_inputs=rel,wrong_vs_same_inputs=diff(torch.stack(wrong),exact),
                routed_vs_cpu=diff(result,Y),shared_vs_cpu=diff(side,S),
                residual_vs_cpu=diff(total,H+S+Y))


if __name__=='__main__':
    torch.set_num_threads(1)
    env = device(1200)
    print(json.dumps(dict(env=env,vllm=vllm.__version__,data=evaluate(*map(Path,sys.argv[1:])))))
