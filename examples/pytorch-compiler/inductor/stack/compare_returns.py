"""Compare two output signatures with CPU TorchInductor.

Run with TORCH_LOGS=post_grad_graphs,output_code to see the two graphs
and their generated wrappers. The companion excerpts use PyTorch 2.7.1+cpu.
"""

import torch


def predict(x, w, b):
    m = x @ w
    y = torch.relu(m + b)
    return y


def with_product(x, w, b):
    m = x @ w
    y = torch.relu(m + b)
    return m, y


@torch.no_grad()
def main():
    torch.set_num_threads(1)
    x = torch.tensor([[1., -2., 3.], [0., 1., -1.]])
    w = torch.tensor([[1., 0.], [2., -1.], [1., 2.]])
    b = torch.tensor([.5, -.5])

    print(f"PyTorch {torch.__version__} on {x.device}, {x.dtype}")
    for model in (predict, with_product):
        run = torch.compile(model, backend="inductor", fullgraph=True, dynamic=False)
        for scale in (1, 2):
            inputs = (scale * x, w, b)
            result = run(*inputs)
            torch.testing.assert_close(result, model(*inputs), rtol=0, atol=0)
            outputs = result if isinstance(result, tuple) else (result,)
            print(model.__name__, f"x * {scale}", *(v.tolist() for v in outputs))


if __name__ == "__main__":
    main()
