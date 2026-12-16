"""Compare token alignment, weighting and document boundaries on CPU."""
from math import log
import torch
from torch.nn import functional as F
from reports import ID, OUTPUT, BOS, EOS, observations, prob, path


def ids(text):
    return torch.tensor([ID[x] for x in text], dtype=torch.long)


def logits_for(text):
    # Keep zero probabilities in the empirical table. Never evaluate ignored rows
    # by multiplying log(0) by zero. Finite logits are used for autograd tests.
    return torch.tensor([[float(prob(h, c)) for c in OUTPUT]
                         for h, _ in observations(text)], dtype=torch.float64).log()


def shifted(labels):
    return F.pad(labels, (0, 1), value=-100)[..., 1:]


def alignment():
    text = "下雨了"
    labels = ids(BOS + text + EOS)
    scores = logits_for(text)
    losses = F.cross_entropy(scores, labels[1:], reduction="none")
    full = F.pad(scores, (0, 0, 0, 1))
    assert torch.allclose(F.cross_entropy(full, shifted(labels)), losses.mean())
    assert abs(losses.sum().item() + log(float(path(text)))) < 1e-12
    print("labels", labels.tolist(), "target rows", shifted(labels).tolist())
    print("losses", losses.tolist(), "mean", losses.mean().item())
    print("shifted twice", shifted(shifted(labels)).tolist())
    for text in ["下雨", "大雨天"]:
        loss = F.cross_entropy(logits_for(text), ids(text + EOS), reduction="sum")
        assert abs(loss.item() + log(float(path(text)))) < 1e-12
    print("per target / per report", (log(8)+log(4))/7, (log(8)/3+log(4)/4)/2)


def packed(prefix, isolate, ignore_boundary, restart=False):
    # Interpret the last EOS of A as an input that may predict the first token of B.
    # With restart, give B its own BOS and discard EOS -> BOS.
    a = BOS + prefix + EOS
    b = (BOS if restart else "") + "大雨天" + EOS
    seq = a + b
    labels = ids(seq)
    if restart or ignore_boundary:
        labels[len(a)] = -100
    target = shifted(labels)
    doc = torch.arange(len(seq)) >= len(a)
    visible = torch.ones(len(seq), len(seq), dtype=torch.bool).tril()
    if isolate:
        visible &= doc[:, None] == doc[None, :]
    # Uniform average over visible values, no position dependence.
    value = (ids(seq) == ID["下"]).double()
    state = (visible.double() @ value) / visible.sum(1)
    return target, state[doc], int((target != -100).sum())


def padding():
    # PAD borrows 6, the id used by the real EOS. Mask by position.
    right = ids("始下雨止止")
    right[-1] = -100
    assert shifted(right).tolist() == [0, 1, 6, -100, -100]
    wrong = right.masked_fill(right == ID[EOS], -100)
    assert shifted(wrong).tolist() == [0, 1, -100, -100, -100]
    left = ids("止始下雨止")
    left[0] = -100
    assert shifted(left).tolist() == [7, 0, 1, 6, -100]
    left[1] = -100
    assert shifted(left).tolist() == [-100, 0, 1, 6, -100]
    print("right / left pad", shifted(right).tolist(), shifted(left).tolist())


def boundaries():
    for isolate in [False, True]:
        for ignore in [False, True]:
            target, state, valid = packed("下雨", isolate, ignore)
            replaced = packed("大雨", isolate, ignore)[1]
            delta = float(state[0] - replaced[0])
            assert delta == (0.0 if isolate else 0.2)
            assert valid == (6 if ignore else 7)
            print("isolate / ignore / targets / count / delta", isolate, ignore,
                  target.tolist(), valid, delta)
    target, state, valid = packed("下雨", True, True, restart=True)
    assert target.tolist() == [0, 1, 6, -100, 4, 1, 5, 6, -100]
    assert state.count_nonzero() == 0 and valid == 7
    print("two starts", target.tolist())
    # A second example isolates the effect of a position-dependent value.
    absolute = torch.arange(9, dtype=torch.float64)[4:]
    restarted = absolute - 4
    assert absolute[:2].mean() == 4.5 and restarted[:2].mean() == 0.5
    print("mean position at 大", float(absolute[:2].mean()), float(restarted[:2].mean()))


if __name__ == "__main__":
    torch.set_num_threads(1)
    alignment()
    boundaries()
    padding()
