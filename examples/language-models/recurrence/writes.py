"""A single fast weight memory with one scalar per address."""
import torch


def update(s, k, v, beta=1., alpha=1.):
    old = alpha*s
    return old + beta*k*(v - k @ old)


def main():
    torch.set_default_dtype(torch.float64)
    a, b = torch.eye(2)
    for rho in (0., .6, 1.):
        k = rho*a + (1.-rho**2)**.5*b
        s = a.clone().requires_grad_()
        loss = .5*(k @ s - 3)**2
        grad, = torch.autograd.grad(loss, (s,))
        new = update(s, k, 3.)
        torch.testing.assert_close(new, s-grad)
        print("overlap", rho, "old address, new address", float(a @ new.detach()), float(k @ new.detach()))
    s = a + 8*b
    for alpha, beta in ((1., 1.), (1., .5), (.5, 1.), (.5, .5)):
        print("alpha, beta", alpha, beta, "state", update(s, a, 3., beta, alpha).tolist())
    # One write removes any difference along the unit key when beta=1.
    torch.testing.assert_close(update(s, a, 3.), update(s+2*a, a, 3.))
    for scale in (1., 2.):
        k, s = scale*a, torch.zeros(2)
        errors = []
        for _ in range(5):
            errors.append(float(3.-k @ s))
            s = update(s, k, 3.)
        print("key length", scale, "errors", errors)


if __name__ == "__main__":
    main()
