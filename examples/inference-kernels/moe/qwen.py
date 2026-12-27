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


def diff(a, b):
    """Relative vector errors along the last dimension."""
    return ((a-b).norm(dim=-1)/b.norm(dim=-1)).tolist()


def audit_down(invoke, captured, reference, scores, result):
    """Replay only the second projection and reduction, reusing the live ordering."""
    args, kw, before_sum = captured
    assert args[10] and args[11] == 1 and before_sum.shape == reference.shape
    assert torch.equal(args[6], scores)
    weighted = reference * scores[..., None]

    def replay(coeff):
        call = list(args)
        call[2] = torch.empty_like(before_sum)
        call[6] = coeff
        invoke(*call, **kw)
        out = torch.empty_like(args[2][:, 0], memory_format=torch.contiguous_format)
        fm.ops.moe_sum(call[2], out)
        return call[2], out.float()

    check, normal = replay(scores)
    assert torch.equal(check, before_sum) and torch.equal(normal, result)
    # Unit weights expose the unweighted output at the same BF16 store.
    raw, _ = replay(torch.ones_like(scores))
    errors = dict(unit=diff(raw.float(), reference),
                  weighted=diff(before_sum.float(), weighted))
    for pair in errors.values():
        assert max(map(max, pair)) < .025

    effects = []
    for r in range(scores.numel()):
        mask = scores.clone()
        mask.view(-1)[r] = 0  # intervention, no renormalization
        terms, after = replay(mask)
        hits = torch.where((terms != before_sum).any(-1).flatten())[0].tolist()
        rows = torch.where((after != normal).any(-1))[0].tolist()
        t, j = divmod(r, scores.size(1))
        assert hits == [r] and rows == [t] and terms[t, j].count_nonzero().item() == 0
        effects.append(dict(zero=r, changed=hits, rows=rows,
                            delta_rel=diff(normal[t]-after[t], weighted[t, j])))
    # Negative control. Wire expert 11's two coefficients to the opposite row,
    # and repeat the same one-coordinate intervention at its input.
    def crossed(a):
        b = a.clone()
        b[:, 2] = a[:, 2].flip(0)
        return replay(b)
    bad_terms, bad_out = crossed(scores)
    mask = scores.clone()
    mask[0, 2] = 0
    changed, bad_after = crossed(mask)
    hits = torch.where((bad_terms != changed).any(-1).flatten())[0].tolist()
    rows = torch.where((bad_out != bad_after).any(-1))[0].tolist()
    assert hits == [10] and rows == [1]
    return dict(term_rel=errors, zero_one=effects,
                crossed=dict(zero=2, changed=hits, rows=rows,
                             rel=diff(bad_out, weighted.sum(1))))


def mismatches(selected, ref, coeff):
    """Swap two coefficients or two unweighted outputs, in FP32 only."""
    assert torch.equal(selected[0], selected[1])
    def reduce(z, a):
        return (z*a[..., None]).sum(1)
    base = reduce(ref, coeff)
    wrong = []
    for j, expert in enumerate(selected[0].tolist()):
        other = ref.clone()
        other[:, j] = ref[:, j].flip(0)
        weights = coeff.clone()
        weights[:, j] = coeff[:, j].flip(0)
        wrong.append(dict(expert=expert, dispatch=[j, j+coeff.size(1)],
                          swap_coeff=diff(reduce(ref, weights), base),
                          swap_output=diff(reduce(other, coeff), base),
                          swap_term=diff(other[:, j], ref[:, j])))
    return wrong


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
    records, keep, second = [], [], []
    original = fm.invoke_fused_moe_kernel
    def observe(*args, **kw):
        keep.append(args[7:10])
        records.append(dict(input=list(args[0].shape), weight=list(args[1].shape),
                            apply=bool(args[10]), divisor=int(args[11]), cfg=args[12]))
        ret = original(*args, **kw)
        if len(records) == 2:
            second.append((args, kw, args[2].clone()))
        return ret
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
        direct.append(branches(row))
        wrong.append(branches(row*a).sum(0))
    reference = torch.stack(direct)
    exact = (reference*scores[..., None]).sum(1)
    assert ids[:, 2].tolist() == [11, 11]
    audit = audit_down(original, second[0], reference, scores, result)
    audit["fp32_swaps"] = mismatches(ids, reference, scores)
    rel = diff(result,exact)
    assert max(rel)<.025
    total = H+side.cpu()+result.cpu()
    return dict(ids=ids.tolist(),weights=scores.tolist(),map=chosen_set,
                max_alpha_delta=(scores.cpu()-alpha).abs().max().item(),calls=records,
                extent=len(order),used=len(valid),order=valid.tolist(),block_experts=experts[:len(valid)//block].tolist(),
                routed_vs_same_inputs=rel,wrong_vs_same_inputs=diff(torch.stack(wrong),exact),
                ownership=audit,
                routed_vs_cpu=diff(result.cpu(),Y),shared_vs_cpu=diff(side.cpu(),S),
                residual_vs_cpu=diff(total,H+S+Y))


if __name__=='__main__':
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    env = device(1200)
    print(json.dumps(dict(env=env,vllm=vllm.__version__,data=evaluate(*map(Path,sys.argv[1:])))))
