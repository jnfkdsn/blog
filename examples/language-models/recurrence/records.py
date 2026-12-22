"""Same eight writes and same five questions. Compare fixed memories and trained readers."""
from itertools import product
import torch

TASKS = ("first", "last", "mean", "second", "undo")


def data():
    # Keys A,B,A,B,A,B,A,B. Ask about each key in turn.
    events = torch.tensor(list(product((0., 1.), repeat=8)), dtype=torch.float64).repeat_interleave(2, 0)
    q = torch.arange(len(events)) % 2
    wanted = events.view(-1, 4, 2)[torch.arange(len(q)), :, q]
    target = torch.stack([wanted[:, 0], wanted[:, -1], wanted.mean(1),
                          wanted[:, 1], wanted[:, -2]], 1)
    return events, q, target


def memories(events, q):
    # The query key is given. Each row sees only records that match this key.
    key = torch.arange(8) % 2
    select = key == q[:, None]
    full = events[select].reshape(-1, 4)
    yield "full", full
    yield "window4", events[:, -4:][select[:, -4:]].reshape(-1, 2)
    total = events.new_zeros(len(q), 2)
    count = torch.zeros_like(total)
    latest = torch.zeros_like(total)
    slots = events.new_zeros(len(q), 2, 4)
    eye = torch.eye(2, dtype=events.dtype)
    for t, v in enumerate(events.T):
        k = eye[t % 2]
        total += v[:, None] * k
        count += k
        latest += (v - latest @ k)[:, None] * k
        # One extra experiment: make the write index part of the key.
        slots[:, :, t//2] += v[:, None] * k
    rows = torch.arange(len(q))
    yield "sum/count", (total / count)[rows, q, None]
    yield "delta1", latest[rows, q, None]
    assert torch.equal(slots[rows, q], full)
    yield "sum+index", slots[rows, q]


def floor(memory, target):
    # Group by accessible data, without training a model.
    keys, idx, counts = torch.unique(memory, dim=0, return_inverse=True, return_counts=True)
    sums = memory.new_zeros(len(keys), target.size(1)).index_add_(0, idx, target)
    ideal = sums / counts[:, None]
    return len(keys), (ideal[idx]-target).square().mean(0)


def fit(memory, target, steps=400):
    # One positional query per task, followed by a task-specific scalar affine map.
    # The one-slot readers have no trainable choice between positions.
    score = memory.new_zeros(len(TASKS), memory.size(1), requires_grad=True)
    gain = memory.new_ones(len(TASKS), requires_grad=True)
    bias = memory.new_zeros(len(TASKS), requires_grad=True)
    opt = torch.optim.Adam([score, gain, bias], lr=.04, foreach=False)
    for _ in range(steps):
        out = memory @ score.softmax(-1).T * gain + bias
        opt.zero_grad(set_to_none=True)
        (out-target).square().mean().backward()
        opt.step()
    with torch.no_grad():
        weight = score.softmax(-1)
        out = memory @ weight.T * gain + bias
        return (out-target).square().mean(0), weight, gain, bias


def show(x):
    return " ".join(f"{y:.7f}" for y in x.tolist())


if __name__ == "__main__":
    torch.set_num_threads(1)
    events, q, y = data()
    print(len(q), "queries", *TASKS)
    for name, memory in memories(events, q):
        n, best = floor(memory, y)
        mse, weights, gain, bias = fit(memory, y)
        assert (mse >= best - 1e-12).all()
        print(name, "classes", n, "floor", show(best))
        print(name, "trained", show(mse))
        for task, w, g, b in zip(TASKS, weights, gain, bias):
            print(task, "weight", show(w), "gain %.7f bias %.7f" % (g, b))
