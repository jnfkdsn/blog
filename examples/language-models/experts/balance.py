"""Differentiating an auxiliary loss vs updating a selection bias between steps."""
import torch

torch.set_num_threads(1)
torch.set_default_dtype(torch.float64)


def switch(probs):
    z = probs.log().requires_grad_()
    p = z.softmax(-1)
    t, n = p.shape
    f = p.argmax(-1).bincount(minlength=n)/t
    loss = n*(f @ p.mean(0))
    dz, = torch.autograd.grad(loss, z)
    manual = n/t * p * (f - (p @ f)[:, None])
    torch.testing.assert_close(dz, manual)
    print("f", f.tolist(), "loss", round(loss.item(), 6),
          "first gradient", [round(v, 6) for v in dz[0].tolist()])
    return loss.item()


def selection(scores, bias, k):
    idx = (scores + bias).topk(k).indices
    weights = scores.gather(-1, idx)
    return idx, weights / weights.sum(-1, keepdim=True)


def control(speed):
    scores = torch.tensor([[.60, .51], [.60, .53], [.6, .57], [.6, .59]])
    b = torch.zeros(2)
    trace = []
    for _ in range(6):
        ids, _ = selection(scores, b, 1)
        counts = ids.flatten().bincount(minlength=2)
        trace.append((round(b[0].item(), 3), counts.tolist()))
        b += speed * torch.sign(2 - counts)
    print(speed, trace)


if __name__ == "__main__":
    l = torch.tensor([[.9, .1]]*4)
    r = l.flip(-1)
    switch(l)
    switch(r)
    switch(torch.cat([l,r]))
    # A nonuniform split with a loss smaller than the balanced reference.
    assert switch(torch.tensor([[.51,.49]]*3 + [[.01,.99]])) < 1
    assert abs(switch(torch.tensor([[.6,.4]]*3 + [[.2,.8]])) - 1) < 1e-12
    scores = torch.tensor([[.80, .55, .50]])
    for correction in (0., .03, .08):
        ids, weight = selection(scores, torch.tensor([0., 0., correction]), 2)
        print(correction, ids.tolist(), [round(v, 6) for v in weight[0].tolist()])
    control(.01)
    control(.1)
