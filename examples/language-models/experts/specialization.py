"""Two trainable scalar experts and a Top-1 router. CPU, full batches."""
import torch


def run(name, start, penalty=0., freeze=None, steps=120):
    # Each training input has payload x=1, target (s + 1/4)x.
    s = torch.tensor([1., 1., -1., -1.])
    c = torch.tensor([1., -1., 1., -1.])
    features = torch.stack([s, c, torch.ones_like(s)], dim=1)
    w = torch.zeros(2, requires_grad=True)
    theta = torch.tensor(start, requires_grad=True)
    print(name, "theta", start, "balance", penalty, "freeze", freeze)
    print(" updates | winners | expert slopes | theta | task loss | p0(row 3)")
    first, previous = None, None
    for t in range(steps + 1):
        p = (features @ theta).sigmoid()  # logits (z,0)
        ids = (p < .5).long()
        gain = torch.where(ids == 0, p, 1-p)
        residual = w[ids] * gain - (s + .25)
        task = .5*residual.square().mean()
        f = (ids == 0).double().mean()
        aux = 2 * (f*p.mean() + (1-f)*(1-p.mean()))
        dw, dr = torch.autograd.grad(task + penalty*aux, (w, theta))

        with torch.no_grad():
            # Differentiate on the current side of the routing boundary.
            manual = torch.zeros_like(w).scatter_add_(0, ids, residual*gain/4)
            dz = (residual*w[ids]*(1-2*ids) + penalty*2*(2*f-1))*p*(1-p)/4
            torch.testing.assert_close(manual, dw)
            torch.testing.assert_close(features.T @ dz, dr)
            if first is None and 1 in ids:
                first = t
            winners = ''.join(map(str, ids.tolist()))
            if winners != previous or t in (1, 2, 3, 10, 40, steps):
                print(f"{t:4d}", winners, *(f"{v.item(): .6f}" for v in (*w, *theta, task, p[2])))
            previous = winners
            if t == steps:
                break
            if freeze != "experts":
                w -= .5*dw
            if freeze != "router":
                theta -= .5*dr
    print("first use of expert 1", first)
    return winners, w.detach(), task.item(), first


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.set_default_dtype(torch.float64)
    start = (.05, .05, .06)
    assignment, slopes, error, _ = run("joint", start)
    assert assignment == "0011" and error < 1e-6
    assert run("fixed experts", start, freeze="experts")[0] == "0001"
    assert run("fixed router", start, freeze="router")[0] == "0001"
    assignment, slopes, error, _ = run("nuisance split", (0., .1, 0.))
    torch.testing.assert_close(slopes[0], slopes[1])
    assert assignment == "0101" and abs(error-.5) < 1e-6
    run("small change", (.001, .1, 0.))
    for coefficient in (0., .2, 1.):
        run("initially one-sided", (.08, .05, 4.), coefficient)
