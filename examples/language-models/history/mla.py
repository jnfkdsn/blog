"""Chapter 20. Compute the same attention using expanded KV and just (c, r).

CPU float64, one sequence, no dropout. The two paths also agree on gradients.
See lite.py for a frozen, pretrained example. All positions start at zero.
"""
import math
import torch


def rotate(x, pos, freq):
    # x: [S,H,R] or [S,1,R], interleaved coordinate pairs
    angle = pos[:, None, None] * freq
    a, b = x[..., ::2], x[..., 1::2]
    return torch.stack((a * angle.cos() - b * angle.sin(),
                        b * angle.cos() + a * angle.sin()), dim=-1).flatten(-2)


def read(qc, qr, c, r, uk, uv, scale, compact):
    # qc,qr contain S queries ending at the last available key. c,r are the full prefix.
    # uk[h]: [content,latent], uv[h]: [value,latent]. r is shared by all heads.
    s, t = len(qc), len(c)
    assert t >= s > 0
    if not compact:
        k = torch.einsum("tc,hdc->thd", c, uk)
        v = torch.einsum("tc,hvc->thv", c, uv)
        all_k = torch.cat([k, r.expand(-1, k.size(1), -1)], dim=-1)
        dot = torch.einsum("shd,thd->hst", torch.cat([qc, qr], dim=-1), all_k)
    else:
        q = torch.einsum("shd,hdc->shc", qc, uk)
        dot = torch.einsum("shc,tc->hst", q, c) + torch.einsum("shr,tr->hst", qr, r[:, 0])
    visible = torch.arange(t)[None, :] <= torch.arange(t-s, t)[:, None]
    prob = (dot * scale).masked_fill(~visible, -torch.inf).softmax(-1)
    if compact:
        x = torch.einsum("hst,tc->shc", prob, c)
        out = torch.einsum("shc,hvc->shv", x, uv)
    else:
        out = torch.einsum("hst,thv->shv", prob, v)
    return dot * scale, prob, out


def main():
    torch.set_num_threads(1)
    torch.manual_seed(13)
    def weight(*shape):
        return torch.randn(*shape, dtype=torch.double, requires_grad=True)
    t, h, d, v, latent = 7, 3, 4, 3, 5
    qc, qr = weight(t, h, d), weight(t, h, 2)
    c, r = weight(t, latent), weight(t, 1, 2)
    uk, uv, out = weight(h, d, latent), weight(h, v, latent), weight(h*v, 8)
    params = qc, qr, c, r, uk, uv, out
    pos, freq = torch.arange(t), torch.tensor([0.63], dtype=torch.double)
    args = qc, rotate(qr, pos, freq), c, rotate(r, pos, freq), uk, uv
    scale = 1 / math.sqrt(d + 2)
    expanded = read(*args, scale, False)
    compact = read(*args, scale, True)
    for name, left, right in zip(("scores", "probability", "heads"), expanded, compact):
        torch.testing.assert_close(left, right)
        print(name, "max error", (left - right).abs().max().item())
    def grad(heads):
        y = heads.flatten(1) @ out
        return torch.autograd.grad(y.square().sum(), params, retain_graph=True)
    errors = []
    for left, right in zip(grad(expanded[2]), grad(compact[2])):
        torch.testing.assert_close(left, right)
        errors.append((left - right).abs().max().item())
    print("gradient max error", max(errors))
    broken = read(*args, 1 / math.sqrt(latent + 2), True)[1]
    print("wrong scale, max probability error", (broken - compact[1]).abs().max().item())
    assert not torch.allclose(broken, compact[1])


if __name__ == "__main__":
    main()
