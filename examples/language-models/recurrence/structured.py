"""A two-coordinate LegS initialization and an S4-style finite kernel.
Dense calculations here isolate identities, not fast production algorithms.
"""
import math
import torch


def on_circle(a, b, c, dt, length):
    eye = torch.eye(len(b))
    # Bilinear discretization, not ZOH.
    left = eye - .5*dt*a
    ab = torch.linalg.solve(left, eye + .5*dt*a)
    bb = torch.linalg.solve(left, dt*b)
    h = bb
    target = []
    for _ in range(length):
        target.append(c @ h)
        h = ab @ h
    target = torch.stack(target)
    p = b/math.sqrt(2)
    normal = a + torch.outer(p,p)
    # Pin the phases and order so that even the deliberately wrong result
    # (applying a readout in the wrong coordinates) is reproducible.
    basis = torch.tensor([[1., 1.], [1j, -1j]])/math.sqrt(2)
    lam = -.5 + .5j*math.sqrt(3)*torch.tensor([1., -1.])
    torch.testing.assert_close(basis.mH @ basis, eye.cdouble())
    torch.testing.assert_close(basis.mH @ normal.cdouble() @ basis, torch.diag(lam))
    u = basis.mH @ p.cdouble()
    rhs = basis.mH @ (dt*b).cdouble()
    row = c @ (eye - torch.linalg.matrix_power(ab, length))
    finite, infinite, wrong_basis = [], [], []
    for k in range(length):
        z = torch.exp(torch.tensor(-2j*math.pi*k/length))
        alpha = .5*dt*(1+z)
        diag = (1-z)-alpha*lam
        # Solve (diag + alpha u u*) w_hat = rhs, with a scalar correction.
        plain, col = rhs/diag, u/diag
        w_hat = plain-alpha*col*(u.conj() @ plain)/(1+alpha*(u.conj() @ col))
        sol = basis @ w_hat
        wrong_basis.append(row.cdouble() @ w_hat)
        torch.testing.assert_close((row.cdouble() @ basis) @ w_hat, row.cdouble() @ sol)
        dense = torch.linalg.solve((1-z)*eye-alpha*a, (dt*b).cdouble())
        torch.testing.assert_close(sol, dense)
        finite.append(row.cdouble() @ sol)
        infinite.append(c.cdouble() @ sol)
    exact = torch.fft.ifft(torch.stack(finite))
    wrapped = torch.fft.ifft(torch.stack(infinite))
    torch.testing.assert_close(target.cdouble(), exact)
    print("length", length, "kernel[:4]", target[:4].tolist())
    print("first entry, mismatched coordinates", torch.fft.ifft(torch.stack(wrong_basis))[0].item())
    print("max error, finite / missing tail correction",
          *(f"{(x-target).abs().max():.4g}" for x in (exact, wrapped)))


if __name__ == "__main__":
    torch.set_default_dtype(torch.float64)
    torch.set_num_threads(1)
    a = torch.tensor([[-1., 0.], [-math.sqrt(3), -2.]])
    b = torch.tensor([1., math.sqrt(3)])
    c = torch.tensor([1., -.5])
    # Continuous impulse response as two warped Legendre functions.
    for t in (0., .1, 1., 2.):
        z = math.exp(-t)
        torch.testing.assert_close(torch.linalg.matrix_exp(a*t) @ b,
                                   b * torch.tensor([z, z*(2*z-1)]))
    for size in (8, 17):
        on_circle(a, b, c, .25, size)
