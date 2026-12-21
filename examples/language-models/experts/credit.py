"""A last-position loss, a causal convolution and two paths to a shared table."""
import torch
import torch.nn.functional as F
from engram import indices, memory, rms, SIZES


def pull(x, g):
    # Unit-gain RMSNorm: J(x)^T g.
    scale = torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-5)
    n = scale * x
    return scale * (g - n * (n*g).mean(-1, keepdim=True))


def run():
    torch.set_default_dtype(torch.float64)
    torch.manual_seed(150)
    torch.set_num_threads(1)
    # 13 positions. The same four-token motif appears three times.
    ids = [1,3,4,5,6,3,4,5,6,3,4,5,6]
    address = indices(ids)
    table = torch.randn(sum(SIZES), 2, requires_grad=True)
    wk, wv = [torch.randn(8, 4) / 3 for _ in range(2)]
    kernel = torch.randn(4, 1, 4)
    h = torch.randn(len(ids), 4, requires_grad=True)
    e = table[address].flatten(1)
    k, v = e @ wk, e @ wv
    gate, u, y = memory(h, k, v, kernel, demo=False)
    head = torch.randn(4, 2)
    logits = (h[-1] + y[-1]) @ head
    loss = F.cross_entropy(logits, torch.tensor(1))
    grads = torch.autograd.grad(loss, (u, v, k, e, table, h))
    # Reverse the last classifier, then the four taps, then the gate.
    with torch.no_grad():
        out = head @ (logits.softmax(-1) - torch.tensor([0.,1.]))
        times = [3, 6, 9, 12]
        taps = kernel[:,0,:].T
        b = (taps * rms(u[times])).sum(0)
        sig = b.sigmoid()
        db = out * (sig + b * sig * (1-sig))
        g = torch.zeros_like(u)
        g[times] = pull(u[times], taps * db)
        g[-1] += out
        dv = gate * g
        dz = gate * (1-gate) * (v*g).sum(-1, keepdim=True)
        dk = pull(k, dz * rms(h)/2)
        query = pull(h, dz * rms(k)/2)
        dh = query.clone()
        dh[-1] += out
        via_value, via_key = dv @ wv.T, dk @ wk.T
        de = via_value + via_key
        dt = torch.zeros_like(table)
        dt.index_add_(0, address.flatten(), de.reshape(-1, 2))
        print("loss", round(loss.item(), 7))
        for label, manual, ref in zip(("u","v","k","e","table","h"), (g,dv,dk,de,dt,dh), grads):
            torch.testing.assert_close(manual, ref, atol=1e-12, rtol=1e-10)
            print(label, f"max_abs_error={(manual-ref).abs().max():.3g}")
        print("position | table indices | norm(du) | norm(dz) | value to e | key to e | query to h")
        for i in times:
            print(i, address[i].tolist(),
                  *(f"{arr[i].norm():.7g}" for arr in (g,dz,via_value,via_key,query)))
        active = (g.norm(dim=1)>0).nonzero().flatten().tolist()
        assert active == times
        # For the old row 9, only the convolution uses u. Differentiate by
        # scaling u radially. dz = (1-alpha) * (dL/dN)^T J_N(u) u.
        m = u[9].square().mean()
        factor = 1e-5 / (m + 1e-5)
        via_scale = (1-gate[9]) * ((taps[2]*db) @ (factor*rms(u[9])))
        torch.testing.assert_close(via_scale, dz[9], atol=1e-12, rtol=1e-10)
        print(f"row 9 mean square={m.item():.8g} radial factor={factor.item():.8g} dz={via_scale.item():.8g}")
        print("nonzero du at", active)
        print("unique table rows used by 4 queries", address[times].unique().numel())
        assert address[6,0] == address[9,0] == 3
        torch.testing.assert_close(dt[3], de[6,:2]+de[9,:2])
        for i in (6,9):
            assert address[i,2] == 20
            print(i, "to table[20]", [round(v,7) for v in de[i,4:6].tolist()])
        print("table[20]", [round(v,7) for v in dt[20].tolist()])
        torch.testing.assert_close(dt[20], de[6,4:6]+de[9,4:6])
    # Eliminate only the epsilon of RMSNorm BEFORE convolution. Update only the table.
    def predict(params):
        features = params[address].flatten(1)
        alpha, _, m = memory(h, features @ wk, features @ wv, kernel, demo=False, conv_eps=0.)
        return alpha, F.cross_entropy((h[-1]+m[-1]) @ head, torch.tensor(1))

    alpha, ideal = predict(table)
    dalpha, update = torch.autograd.grad(ideal, (alpha, table))
    with torch.no_grad():
        next_alpha, _ = predict(table - .1 * update)
        print(f"conv_eps=0, dL/dalpha[9]={dalpha[9].item():.3g}",
              f"before={alpha[9].item():.7f} after={next_alpha[9].item():.7f}")
        assert abs(dalpha[9].item()) < 1e-12
        assert abs((alpha[9]-next_alpha[9]).item()) > 1e-4


if __name__ == "__main__":
    run()
