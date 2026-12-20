"""Causal kernel attention, online softmax, and a positive-feature approximation."""
import math
import torch


def direct(q, k, v):
    weights = (q @ k.T).tril()
    if not (weights.sum(1) > 0).all():
        raise ValueError("need positive row mass")
    return (weights @ v) / weights.sum(1, keepdim=True)


def prefix(q, k, v):
    state = q.new_zeros((q.shape[1], v.shape[1]))
    mass = torch.zeros_like(q[0])
    rows = []
    for a, b, c in zip(q, k, v, strict=True):
        state = state + torch.outer(b, c)
        mass = mass + b
        if (a @ mass).item() <= 0:
            raise ValueError("need positive row mass")
        rows.append((a @ state) / (a @ mass))
    return torch.stack(rows), state, mass


def online(q, k, v):
    # One specified query. The three statistics have to be rebuilt for a new query.
    peak, weight, num = -math.inf, 0., torch.zeros_like(v[0])
    for key, val in zip(k, v, strict=True):
        score = float(q @ key)
        high = max(peak, score)
        old, new = math.exp(peak - high), math.exp(score - high)
        peak, weight, num = high, old * weight + new, old * num + new * val
    return num / weight


def main():
    torch.set_num_threads(1)
    torch.set_default_dtype(torch.float64)
    torch.manual_seed(24)
    q = torch.tensor([[2., 1.], [1., 2.], [1., 1.]])
    k = torch.tensor([[1., 0.], [1., 0.], [0., 1.]])
    v = torch.tensor([[1.], [3.], [8.]])
    for order in ([0, 1, 2], [1, 0, 2]):
        out, state, mass = prefix(q, k[order], v[order])
        torch.testing.assert_close(out, direct(q, k[order], v[order]))
        print("order", order, "outputs", out.flatten().tolist(),
              "final state", state.flatten().tolist(), "mass", mass.tolist())
    a, b, c = torch.randn(3, 17, 4) * .6
    exact = (a @ b.T).masked_fill(torch.ones(17, 17).triu(1).bool(), -torch.inf).softmax(1) @ c
    for t in range(len(a)):
        torch.testing.assert_close(online(a[t], b[:t+1], c[:t+1]), exact[t])
    print("online softmax matched all 17 causal queries (restarted per query)")
    # Inputs already incorporate the attention scale. Independent Gaussian draws.
    draws = torch.randn(2048, 4)
    for r in (8, 32, 128, 512, 2048):
        def phi(x):
            return (x @ draws[:r].T - .5 * x.square().sum(-1, keepdim=True)).exp() / math.sqrt(r)
        qf, kf = phi(a), phi(b)
        explicit = direct(qf, kf, c)
        recurrent = prefix(qf, kf, c)[0]
        torch.testing.assert_close(explicit, recurrent)
        print("features", r, "max error vs same kernel / vs softmax",
              f"{(explicit-recurrent).abs().max():.3g}", f"{(exact-recurrent).abs().max():.6f}")
    # For q = 0 even the complete set of three statistics cannot
    # encode which of the two keys carried the larger value.
    keys = torch.tensor([[-1.], [1.]])
    for begin in (0., 1.):
        print("fixed query", begin, "two histories",
              [round(online(torch.tensor([begin]), keys, x).item(), 6)
               for x in (v[:2], v[:2].flip(0))])


if __name__ == "__main__":
    main()
