"""Write past inputs to the boundary and read them only at strictly later times."""
import torch


def ranks(a, b, c):
    n = len(b)
    power = lambda i: torch.linalg.matrix_power(a, i)
    reach = torch.stack([power(i) @ b for i in range(n)], dim=1)
    see = torch.stack([c @ power(i+1) for i in range(n)])
    hankel = torch.stack([torch.stack([c @ power(i+j+1) @ b for j in range(n)])
                          for i in range(n)])
    torch.testing.assert_close(hankel, see @ reach)
    return [int(torch.linalg.matrix_rank(m)) for m in (reach, see, hankel)], hankel


if __name__ == "__main__":
    torch.set_default_dtype(torch.float64)
    torch.set_num_threads(1)
    a, b, c = torch.diag(torch.tensor([.9, .5])), torch.ones(2), torch.tensor([1., -1.])
    dims, h = ranks(a, b, c)
    print("two decays, reach / observe / Hankel", dims)
    print(h, "det", round(torch.linalg.det(h).item(), 6))
    print("oldest first [2,3], future response", h @ torch.tensor([3., 2.]))
    assert dims == [2, 2, 2]
    # y_t computed after update. The 3rd channel cannot be written, the 4th
    # cannot be read, and the 5th passes only the current input to y_t.
    a5 = torch.diag(torch.tensor([.9, .5, .7, .6, 0.]))
    b5, c5 = torch.tensor([1., 1., 0., 1., 1.]), torch.tensor([1., -1., 1., 0., 2.])
    flags, h5 = ranks(a5, b5, c5)
    print("augmented, reach / observe / Hankel", flags, "current gain", (c5 @ b5).item())
    assert flags == [4, 3, 2]
    # A coordinate change makes it harder to spot redundant states.
    t = torch.eye(5) + torch.ones(5, 5)
    inv = torch.linalg.inv(t)
    moved = t @ a5 @ inv, t @ b5, c5 @ inv
    other, ht = ranks(*moved)
    # The numerical rank of a nearly dependent small matrix is sensitive to roundoff.
    print("change of basis, Hankel error", f"{(h5-ht).abs().max():.3g}")
    torch.testing.assert_close(h5, ht)
    s, u, v = torch.zeros(2), torch.zeros(5), torch.zeros(5)
    for x in (2., 3., 0., 0., -1., 4., 1.):
        s, u = a @ s + b*x, a5 @ u + b5*x
        v = moved[0] @ v + moved[1]*x
        torch.testing.assert_close(c5 @ u, c @ s + 2*x)
        torch.testing.assert_close(moved[2] @ v, c5 @ u)
    # A direct term can carry the entire gain of a memoryless system.
    print("A=0, B=C=1", ranks(torch.zeros(1,1), torch.ones(1), torch.ones(1))[0])
    # A cumulative sum uses a single state, even with a full-rank causal matrix.
    m = torch.ones(4, 4).tril()
    print("cumulative sum, full / across", int(torch.linalg.matrix_rank(m)),
          int(torch.linalg.matrix_rank(m[2:, :2])))
