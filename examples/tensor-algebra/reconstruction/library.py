"""Compare the scalar definition with PyTorch on CPU. No timing measurements."""
import torch
from torch.nn import functional as F

from windows import Windows


def signal(xs):
    return torch.tensor(xs, dtype=torch.float64).reshape(1, 1, -1).requires_grad_()


def flat(x):
    # These examples have small, exactly representable integer results.
    values = x.detach().flatten().tolist()
    assert all(v.is_integer() for v in values)
    return list(map(int, values))


def check_window(plan, samples, weights):
    x = signal(samples)
    opts = dict(kernel_size=(1, plan.k), stride=(1, plan.stride),
                dilation=(1, plan.dilation))
    # Explicit padding also supports different left and right boundaries.
    padded = F.pad(x.unsqueeze(2), (plan.left, plan.right))
    cols = F.unfold(padded, **opts)
    assert cols[0].T.tolist() == plan.unfold(samples)
    v = torch.tensor(weights, dtype=x.dtype).T.unsqueeze(0)
    both = F.fold(v, (1, padded.size(-1)), **opts)
    back = both[..., plan.left:plan.left+plan.n]
    score = (cols * v).sum()
    dx, = torch.autograd.grad(score, x)
    assert flat(back) == plan.fold(weights) == flat(dx)
    assert score == (x * back.squeeze(2)).sum()
    return flat(back), score.item()


def demo():
    print("PyTorch", torch.__version__, "CPU")
    for plan in (Windows(5, 3), Windows(5, 2, 2, 2), Windows(5, 3, 2, left=1, right=2)):
        ones = plan.unfold([1]*5)
        print("coverage", check_window(plan, [1]*5, ones)[0])
        tagged = [[10*t+j+1 for j in range(plan.k)] for t in range(len(ones))]
        print("tagged", check_window(plan, [1, 2, 4, 8, 16], tagged))
    back, score = check_window(Windows(5, 3, 2), [1, 2, 4, 8, 16],
                               [[1, 2, 3], [10, 20, 30]])
    print("fold = gradient", back, "score", score)
    empty = Windows(5, 3, dilation=3)
    assert empty.unfold([1]*5) == []
    try:
        F.unfold(torch.ones(1, 1, 1, 5), (1, 3), dilation=(1, 3))
    except RuntimeError as err:
        print("empty window table", type(err).__name__, str(err))
    else:
        print("empty window table accepted")
    v, w = signal([4, -1]), signal([2, -1, 3])
    for p in (0, 1):
        for q in (0, 1):
            plan = Windows(5 - 2*p + q, 3, 2, 1, p, p)
            x = signal(range(1, plan.n+1))
            y = F.conv1d(x, w, stride=2, padding=p)
            assert flat(y) == plan.apply(flat(x), flat(w))
            z = F.conv_transpose1d(v, w, stride=2, padding=p, output_padding=q)
            dx, dw = torch.autograd.grad(y, (x, w), v)
            assert flat(dx) == flat(z) == plan.transpose(flat(v), flat(w))
            expected_dw = [sum(u * a for u, a in zip(flat(v), column))
                           for column in zip(*plan.unfold(flat(x)))]
            assert flat(dw) == expected_dw
            assert (v*y).sum() == (dx*x).sum() == (dw*w).sum()
            print("p q", p, q, "forward", flat(y), "signal", flat(z), "kernel", flat(dw))


if __name__ == "__main__":
    torch.set_num_threads(1)
    demo()
