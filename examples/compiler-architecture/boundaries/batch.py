"""Hold K and N fixed. Compare the library result, not a guessed instruction sequence."""
import torch


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(torch.__version__, "threads", torch.get_num_threads(), torch.get_float32_matmul_precision())
    for m in (1, 2, 3, 4, 5, 8, 16):
        a, w = torch.zeros(m, 16), torch.zeros(16, 16)
        a[:, 0], a[:, 1] = 1, -(1 + 2.**-13)
        w[0, :], w[1, :] = 1, 1 - 2.**-13
        z = torch.zeros(m, 16)
        for k in range(16):
            term = a[:, k:k+1] * w[k:k+1, :]
            z = z + term
        actual = a @ w
        assert (z == 0).all()
        print("M", m, "separate", torch.unique(z).tolist(), "mm", torch.unique(actual).tolist())
