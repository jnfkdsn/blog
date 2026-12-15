"""CPU reference for fine-grained/shared experts and selection-only route bias.

Gate semantics follow DeepSeek-V3's sigmoid + bias + grouped selection branch,
fixed source 9b4e9788e4a3a731f7567338ed15d3ec549ce03b. Uses FP64 to isolate
semantic differences; does not implement the distributed or FP8 model.
"""
import argparse
import json
from pathlib import Path

import torch
from model import swiglu
from moe import make_weights, token_reference, grouped_reference


def modern_route(logits, bias, k, groups=1, keep_groups=1, scale=1.0):
    t, e = logits.shape
    assert e % groups == 0 and 1 <= keep_groups <= groups
    assert 1 <= k <= keep_groups * (e // groups)
    scores = logits.sigmoid()
    selection = scores + bias
    if groups > 1:
        assert e // groups >= 2
        grouped = selection.view(t, groups, e // groups)
        group_score = grouped.topk(2, dim=-1).values.sum(-1)
        chosen = group_score.topk(keep_groups, dim=-1).indices
        allowed = torch.zeros((t, groups), dtype=torch.bool).scatter_(1, chosen, True)
        selection = grouped.masked_fill(~allowed[:, :, None], -torch.inf).view(t, e)
    ids = selection.topk(k, dim=-1).indices
    weights = scores.gather(1, ids)
    weights = scale * weights / weights.sum(-1, keepdim=True)
    return ids, weights


def route_loop(logits, bias, k, groups, keep_groups, scale):
    """Independent scalar ordering reference, distinct scores in test inputs."""
    all_ids, all_weights = [], []
    for row in logits.sigmoid().tolist():
        adjusted = [s + float(b) for s, b in zip(row, bias)]
        width = len(row) // groups
        candidates = list(range(len(row)))
        if groups > 1:
            by_group = [list(range(g * width, (g + 1) * width)) for g in range(groups)]
            group_values = [sum(sorted((adjusted[e] for e in ids), reverse=True)[:2])
                            for ids in by_group]
            allowed = sorted(range(groups), key=lambda g: group_values[g], reverse=True)[:keep_groups]
            candidates = [e for g in allowed for e in by_group[g]]
        ids = sorted(candidates, key=lambda e: adjusted[e], reverse=True)[:k]
        den = sum(row[e] for e in ids)
        all_ids.append(ids)
        all_weights.append([scale * row[e] / den for e in ids])
    return torch.tensor(all_ids), torch.tensor(all_weights, dtype=logits.dtype)


def check():
    torch.set_num_threads(1)
    rng = torch.Generator().manual_seed(2309)
    scores = torch.tensor([[.8, .7, .6, .1]], dtype=torch.float64)
    logits = torch.logit(scores)
    zero = torch.zeros(4, dtype=torch.float64)
    bias = torch.tensor([0., -.3, .25, 0.], dtype=torch.float64)
    before = modern_route(logits, zero, 2)
    after = modern_route(logits, bias, 2)
    unchanged = modern_route(logits, torch.tensor([.02, -.01, 0., 0.]), 2)
    assert before[0].tolist() == [[0, 1]] and after[0].tolist() == [[2, 0]]
    torch.testing.assert_close(before[1], unchanged[1], rtol=0, atol=0)
    errors = []
    for t in (1, 7, 31):
        ll = torch.randn(t, 8, generator=rng, dtype=torch.float64)
        bb = .1 * torch.randn(8, generator=rng, dtype=torch.float64)
        for groups, keep, k in ((1, 1, 2), (4, 1, 2), (4, 2, 3), (2, 2, 5)):
            ids, w = modern_route(ll, bb, k, groups, keep, 2.5)
            ri, rw = route_loop(ll, bb, k, groups, keep, 2.5)
            assert torch.equal(ids, ri)
            torch.testing.assert_close(w, rw, rtol=1e-14, atol=1e-14)
            torch.testing.assert_close(w.sum(-1), torch.full((t,), 2.5, dtype=w.dtype))
            if groups > 1:
                assert all(len(set((row // (8 // groups)).tolist())) <= keep for row in ids)
            errors.append((w-rw).abs().max().item())

    # Splitting the hidden dimension is algebraically exact when all pieces
    # contribute equally; independently routing the pieces defines a new model.
    x = torch.randn(5, 4, generator=rng, dtype=torch.float64)
    g, u, d = (a[0] for a in make_weights(1, 4, 12))
    dense = swiglu(x, g, u, d)
    pieces = sum(swiglu(x, g[:, s:s+4], u[:, s:s+4], d[s:s+4]) for s in (0, 4, 8))
    torch.testing.assert_close(dense, pieces, rtol=1e-12, atol=1e-12)

    ids, w = modern_route(torch.randn(5, 8, generator=rng, dtype=torch.float64),
                          torch.zeros(8, dtype=torch.float64), 3, 4, 2, 2.5)
    experts = make_weights(8, 4, 6)
    shared = make_weights(1, 4, 6, seed=29)
    shared_y = swiglu(x, *(a[0] for a in shared))
    yt = token_reference(x, ids, w, *experts) + shared_y
    yg = grouped_reference(x, ids, w, *experts) + shared_y
    torch.testing.assert_close(yt, yg, rtol=1e-12, atol=1e-12)

    group_scores = torch.tensor([[.9, .1, .8, .79, .7, .69, .6, .59]], dtype=torch.float64)
    unconstrained = modern_route(torch.logit(group_scores), torch.zeros(8), 2)
    constrained = modern_route(torch.logit(group_scores), torch.zeros(8), 2, 4, 1)
    assert unconstrained[0].tolist() == [[0, 2]] and constrained[0].tolist() == [[2, 3]]
    # One bounded feedback step illustrates direction, not convergence or quality.
    repeated = logits.repeat(8, 1)
    counts0 = torch.bincount(modern_route(repeated, zero, 2)[0].flatten(), minlength=4)
    step_bias = .2 * torch.sign(torch.tensor(4) - counts0).to(torch.float64)
    counts1 = torch.bincount(modern_route(repeated, step_bias, 2)[0].flatten(), minlength=4)
    return dict(torch=torch.__version__, device='cpu', dtype='float64',
                source_commit='9b4e9788e4a3a731f7567338ed15d3ec549ce03b',
                route_reference_cases=len(errors), max_route_error=max(errors),
                selection_bias=dict(before_ids=before[0].tolist(), before_weights=before[1].tolist(),
                                    after_ids=after[0].tolist(), after_weights=after[1].tolist(),
                                    same_set_weights_unchanged=True),
                group_limit=dict(unrestricted=unconstrained[0].tolist(), limited=constrained[0].tolist()),
                fine_split_max_error=(dense-pieces).abs().max().item(),
                shared_routed_max_error=(yt-yg).abs().max().item(),
                feedback_one_step=dict(counts_before=counts0.tolist(), bias=step_bias.tolist(), counts_after=counts1.tolist()),
                router_gemm_to_expert_flops=8/(3*2*256),
                scope='CPU semantic reference; no model quality, GPU speed or distributed training claim')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--output', type=Path, default=Path(__file__).resolve().parents[1] / 'runs/irregular/modern_moe.json')
    args = p.parse_args()
    report = check()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))
