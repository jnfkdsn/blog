"""Local gradients for one possible RVQ training rule. No audio model is needed."""
import torch


def nearest(z, books):
    # Return the selected vectors. Code indices are held fixed by autograd.
    residual = z
    rows = []
    for book in books:
        index = (residual - book).square().argmin()
        entry = book[index]
        rows.append(entry)
        residual = residual - entry.detach()
    return rows


def run():
    torch.set_default_dtype(torch.float64)
    z = torch.tensor(3.2, requires_grad=True)
    books = [torch.tensor(row, requires_grad=True) for row in [[0., 4.], [-1., 0., 2.]]]
    # Identity decoder and a fixed target. The target must not move with z.
    target = 3.5

    def loss(y):
        return (y - target).square()

    rows = nearest(z, books)
    hard = sum(rows)
    eps = 1e-5
    slope = (loss(sum(nearest(z + eps, books))) -
             loss(sum(nearest(z - eps, books)))) / (2 * eps)
    print("selected", [e.item() for e in rows], "finite difference", slope.item())
    assert hard == 3 and slope == 0

    # One straight-through path across the whole sum, not one for each codebook.
    proxy = z + (hard - z).detach()
    assert proxy == hard
    c = hard.detach()
    objectives = {
        "hard": loss(hard),
        "straight-through": loss(proxy),
        "dictionary": sum((e - residual.detach()).square()
                          for e, residual in zip(rows, [z, z - rows[0]], strict=True)),
        "commitment": 0.25 * (z - c).square(),
    }
    expected = {
        "hard": (None, [0., -1.], [-1., 0., 0.]),
        "straight-through": (-1., None, None),
        "dictionary": (None, [0., 1.6], [-0.4, 0., 0.]),
        "commitment": (0.1, None, None),
    }
    for name, objective in objectives.items():
        grads = torch.autograd.grad(objective, (z, *books), allow_unused=True, retain_graph=True)
        print(name, "grad z, C1, C2",
              [None if g is None else g.round(decimals=6).tolist() for g in grads])
        for actual, wanted in zip(grads, expected[name], strict=True):
            if wanted is None:
                assert actual is None
            else:
                torch.testing.assert_close(actual, torch.tensor(wanted))

    double = sum(z + (e - z).detach() for e in rows)
    assert double == hard
    grad = torch.autograd.grad(loss(double), z)[0]
    print("two identity paths, grad z", grad.item())
    assert grad == -2


if __name__ == "__main__":
    run()
