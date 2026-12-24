"""Observe torch.addmm's CPU operand copies. PyTorch 2.7.1, dense FP32."""
import torch
from matrix import example, reference


def profile(a, w, b, expected, name):
    out = torch.full((a.shape[0], w.shape[1]), float("nan"))
    with torch.autograd.profiler.profile(record_shapes=True, use_kineto=False) as events:
        torch.addmm(b, a, w, out=out)
    torch.testing.assert_close(out, expected, rtol=0, atol=0)
    print(name, "A stride", a.stride(), "out", tuple(out.shape))
    for event in events.function_events:
        if event.name in ("aten::copy_", "aten::clone"):
            print(" ", event.name, event.input_shapes[0], "inside", event.cpu_parent.name)


if __name__ == "__main__":
    print(torch.__version__, torch.version.git_version)
    torch.set_num_threads(1)
    arrays = example()
    a, w, b = [torch.tensor(v, dtype=torch.float32) for v in arrays]
    expected = torch.tensor(reference(*arrays), dtype=torch.float32)
    padded = torch.full((3, 14), float("nan"))
    padded[:, ::2] = a
    for name, matrix in [("row", a), ("column", a.T.contiguous().T),
                         ("gaps", padded[:, ::2])]:
        profile(matrix, w, b, expected, name)
    print("t[0,16]", expected[0, 16].item())
    empty = torch.addmm(b, a[:, :0], w[:0, :])
    assert torch.equal(empty, b.expand(3, 17))
    print("K=0, first row", empty[0].tolist())
    x = torch.tensor([[0.], [1.]])
    print("large bias", torch.addmm(torch.tensor([2.**24]), x, torch.ones(1, 1)).tolist())
