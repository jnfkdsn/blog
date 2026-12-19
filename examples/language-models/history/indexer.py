"""A single causal row, three legal positions. CPU PyTorch; no learned weights."""
import torch

torch.set_default_dtype(torch.float64)


def scores(query, keys, weights):
    return weights @ (query @ keys.T).relu()


def main():
    # Two index heads with signed weights. Their output supervises no other branch.
    keys = torch.tensor([[1., 0.], [2., 0.], [3., 1.]])
    query = torch.eye(2)
    z = scores(query, keys, torch.tensor([-1., 0.])).requires_grad_()
    ids = z.topk(2).indices
    # The main attention teacher can itself be represented as softmax(log(p)).
    p = torch.tensor([[.68, .28, .04], [.02, .02, .96]])
    target = p.mean(0)
    assert ids.tolist() == [0, 1]
    print("scores", z.tolist(), "teacher mean", target.tolist(), "selected", ids.tolist())
    for support in (torch.arange(3), ids):
        # Recompute each main head on the selected set before averaging.
        heads = p[:, support]
        teacher = (heads / heads.sum(-1, keepdim=True)).mean(0)
        pred = z[support].log_softmax(0)
        loss = (teacher * (teacher.log() - pred)).sum()
        grad, = torch.autograd.grad(loss, z)
        analytic = torch.zeros_like(z)
        analytic[support] = pred.exp() - teacher
        torch.testing.assert_close(grad, analytic)
        print("support", support.tolist(), "target", teacher.tolist(), "gradient wrt scores", grad.tolist())
        if len(support) == 2:
            assert grad[2] == 0
    # Values for one scalar output coordinate, same in both heads.
    vals = torch.tensor([0., 0., 1.])
    full = p @ vals
    partial = p[:, ids] / p[:, ids].sum(-1, keepdim=True)
    print("head outputs", full.tolist(), "after selection", (partial @ vals[ids]).tolist())
    # Maximize captured mean probability; this is not a minimax guarantee.
    best = target.topk(2).indices
    print("best pair by mean", best.tolist(), "missed per head", (1-p[:, best].sum(-1)).tolist())
    # Changing only the head weights can bring back an omitted position.
    z2 = scores(query, keys, torch.tensor([-.1, 1.]))
    print("next scores over same keys", z2.tolist(), "selected", z2.topk(2).indices.tolist())
    assert z2.argmax() == 2


if __name__ == "__main__":
    main()
