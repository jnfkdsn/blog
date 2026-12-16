"""Two ways to read grouped K/V and two ways to expand them. CPU, no external model."""
import torch
from torch.nn.functional import scaled_dot_product_attention as sdpa


def grouped(q, k, v, allowed):
    # q[B,H,S,d], k/v[B,G,T,d]. Pack heads per group with queries, not with keys.
    b, h, s, d = q.shape
    g = k.size(1)
    assert h % g == 0 and allowed.shape == (s, k.size(2))
    queries = q.reshape(b, g, h//g, s, d)
    score = queries @ k[:, :, None].transpose(-1, -2)
    a = (score / d**0.5).masked_fill(~allowed, -torch.inf).softmax(-1)
    return (a @ v[:, :, None]).reshape_as(q), a


def main():
    torch.set_num_threads(1)
    torch.manual_seed(15)
    # Width 1 makes the scale 1. Same K and V, opposite preferences.
    k = torch.tensor([[[[1.], [-1.]]]], dtype=torch.float64)
    v = k.new_tensor([[[[2.], [8.]]]])
    query = k.transpose(1, 2)
    y, a = grouped(query, k, v, torch.ones(1, 2, dtype=torch.bool))
    print("same history", a.reshape(2, 2).tolist(), y.flatten().tolist())
    for h, g in [(4, 4), (4, 2), (4, 1), (14, 2)]:
        r = h//g
        q, k, v = [torch.randn(1, heads, seq, 4, dtype=torch.float64, requires_grad=True)
                   for heads, seq in [(h, 2), (g, 5), (g, 5)]]
        mask = torch.arange(5) <= 3 + torch.arange(2)[:, None]
        target, _ = grouped(q, k, v, mask)
        expanded = k[:, :, None].expand(1, g, r, 5, 4)
        repeated = expanded.reshape(1, h, 5, 4)
        torch.testing.assert_close(repeated, k.repeat_interleave(r, dim=1))
        oracle = sdpa(q, repeated, v.repeat_interleave(r, dim=1), attn_mask=mask)
        torch.testing.assert_close(target, oracle)
        signal = torch.randn_like(target)
        a = torch.autograd.grad(target, (q,k,v), signal)
        b = torch.autograd.grad(oracle, (q,k,v), signal)
        torch.testing.assert_close(a, b)
        wrong = sdpa(q, k.repeat(1,r,1,1), v.repeat(1,r,1,1), attn_mask=mask)
        err = (wrong-target).detach().abs().max().item()
        if 1 < g < h:
            assert err > 0.1
        else:
            torch.testing.assert_close(wrong, target)
        print("H,G", h, g, "index", torch.arange(g).repeat_interleave(r).tolist(),
              "other", torch.arange(g).repeat(r).tolist(), "wrong max", round(err, 6))
        print("K storage bytes compact, expand, reshape",
              [t.untyped_storage().nbytes() for t in (k, expanded, repeated)],
              "shares", [k.data_ptr() == t.data_ptr() for t in (expanded, repeated)])
    # A two-query, two-source scalar example: mean K and mean V are both zero.
    old_k = k.new_tensor([[1., -1.], [-1., 1.]])
    old_v = 2*old_k
    old = (old_k.softmax(-1) * old_v).sum(-1)
    merged = (old_k.mean(0).softmax(-1) * old_v.mean(0)).sum()
    print("opposite heads, per-head vs merged", old.tolist(), merged.item())


if __name__ == '__main__':
    main()
