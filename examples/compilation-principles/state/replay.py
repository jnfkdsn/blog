"""PyTorch 2.7.1+cpu, eager, non-reentrant activation checkpointing."""
import torch
from torch.utils.checkpoint import checkpoint


def evaluate(preserve, intervening):
    torch.manual_seed(123)
    x = torch.arange(1, 17, dtype=torch.float64, requires_grad=True)
    masks = []

    def layer(z):
        mask = (torch.rand_like(z) >= 0.5).to(z.dtype) * 2
        masks.append(mask.clone())  # observation only, not an input to the replay
        return z * mask

    y = (layer(x) if preserve is None else
         checkpoint(layer, x, use_reentrant=False, preserve_rng_state=preserve))
    torch.rand(intervening, dtype=x.dtype)
    before = torch.get_rng_state()
    y.sum().backward()
    after = torch.get_rng_state()
    tail = torch.rand(8, dtype=x.dtype)
    assert torch.equal(y, x.detach() * masks[0]) and torch.equal(x.grad, masks[-1])
    return y.detach(), x.grad, masks, torch.equal(before, after), tail


def main():
    print(torch.__version__, "eager CPU FP64 seed 123")
    for draws in (0, 5):
        ref, grad, masks, restored, after = evaluate(None, draws)
        assert len(masks) == 1 and restored
        print("intervening", draws, "loss", float(ref.sum()), "forward mask", masks[0].int().tolist())
        for restore in (True, False):
            y, g, history, same_state, tail = evaluate(restore, draws)
            assert len(history) == 2 and torch.equal(ref, y)
            wrong = (grad != g).nonzero().flatten().tolist()
            print("preserve", restore, "different gradient positions", wrong,
                  "same state", same_state, "same next draws", torch.equal(tail, after))
            if restore:
                assert not wrong and same_state and torch.equal(tail, after)


if __name__ == "__main__":
    main()
