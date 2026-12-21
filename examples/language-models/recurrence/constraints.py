"""Compare simultaneous interpolation, least squares and one pass of Delta Rule."""
import torch


def test(k, v):
    # Columns are independent readouts; use the Moore-Penrose solution.
    state = torch.linalg.pinv(k) @ v
    residual = k @ state - v
    torch.testing.assert_close(k.T @ residual, torch.zeros_like(state))
    print("rank K / [K,V]", int(torch.linalg.matrix_rank(k)),
          int(torch.linalg.matrix_rank(torch.cat((k,v), 1))))
    print("minimum norm LS", state.T, "predictions", (k @ state).T,
          "squared error", round(residual.square().sum().item(), 8))
    for order in ([0,1,2], [2,1,0]):
        s = torch.zeros_like(state)
        for i in order:
            s += torch.outer(k[i], v[i]-k[i] @ s)  # unit keys, step 1
        print("writes", order, s.T, "squared error", round((k@s-v).square().sum().item(), 8))
        assert (k@s-v).norm() + 1e-12 >= residual.norm()


if __name__ == "__main__":
    torch.set_default_dtype(torch.float64)
    k = torch.tensor([[1.,0.], [0.,1.], [.6,.8]])
    for target in (1., 1.4):
        test(k, torch.tensor([[1.],[1.],[target]]))
    test(k, torch.tensor([[1.,2.],[1.,-1.],[1.4,1.]]))
