"""Hold a GPU route fixed. Compare the same expert projections at three packing costs."""
import json
import torch
import torch.nn.functional as F
import triton
from layer import (CASES, activate, combine, device, gemm, make_rows, measure,
                   mul, pack_rows, plan)


def prepare(hist, router, up, down):
    x, expected = make_rows(hist)
    logits, ids = F.linear(x, router).float().topk(2)
    weights = logits.softmax(-1)
    assert torch.equal(ids, expected)
    layout = plan(ids.int())
    order, inv, ex, used = layout
    # No host read during capture or replay. Keep the full launch grid even
    # in the truncated cases. The gemm guard reads used for every variant.
    u, r = used.item(), ids.numel()
    assert u == sum((m+15)//16*16 for m in hist) <= len(order)
    assert sorted(order[order < r].tolist()) == list(range(r))
    assert inv.min() >= 0 and inv.max() < u and (order[u:] == r).all()
    assert torch.equal(order[inv], torch.arange(r, device=x.device))
    assert torch.equal(ex[inv//16], ids.flatten())
    short = (order[:u], inv, ex, used)
    assert u % 16 == 0 and up.size(1) % 64 == down.size(1) % 64 == 0

    def covered(a, w):
        # Every row in [0,u) (including within-block padding) is written.
        # No call with capacity rows is allowed on this path.
        n, k = w.shape[1:]
        y = a.new_empty((u, n))
        gemm[(len(ex), n//64)](a,w,short[0],ex,used,y,u,k,n,1,True)
        return y

    def indirect():
        z = activate(mul(x, up, layout, False, True))
        return combine(mul(z, down, layout, False, False), weights)

    def packed(table, clear):
        a = pack_rows(x, table)
        z = activate(mul(a, up, table, True, True) if clear else covered(a, up))
        d = mul(z, down, table, True, False) if clear else covered(z, down)
        return combine(d.index_select(0, inv), weights)

    cases = dict(indirect=indirect, capacity=lambda: packed(layout, True),
                 aligned_clear=lambda: packed(short, True),
                 aligned=lambda: packed(short, False))
    ref = indirect()
    assert torch.isfinite(ref).all()
    for f in cases.values():
        torch.testing.assert_close(f(), ref, rtol=0, atol=0)
    return dict(hist=hist, rows=r, used=u, capacity=len(order), grid=len(ex)*8,
                order=order.tolist()), cases


if __name__ == '__main__':
    env = device(1400)
    torch.manual_seed(1705)
    router = torch.eye(16, 512, device='cuda', dtype=torch.bfloat16)
    up, down = [(torch.randn(16,512,k,device='cuda')/k**.5).bfloat16() for k in (512,256)]
    data, cases = {}, {}
    for name, hist in dict(tiny=[1]*8+[0]*8, **CASES, large=[128]*16).items():
        data[name], group = prepare(hist, router, up, down)
        cases.update({name+'-'+k:f for k, f in group.items()})
    times = measure(cases, repeat=8)
    for name in data:
        data[name]['time'] = {k:times[name+'-'+k] for k in group}
    print(json.dumps(dict(env=env, triton=triton.__version__, data=data)))
