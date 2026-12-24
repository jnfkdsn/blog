"""Section 7.5. CPU tensor checks for one broadcasted addition, PyTorch 2.7.1."""
import torch


def center(x):
    return x - x.amax(dim=1, keepdim=True)


def compare(x, c):
    """Small, exactly representable integer examples, with one offset per row."""
    height, width = torch.broadcast_shapes(x.shape, c.shape)
    reference = center(x + c)
    dropped = center(x)
    # Materialize separate rows because the caller may write the returned table.
    restored = dropped.expand(height, width).clone()
    return reference, dropped, restored


def run():
    x = torch.tensor([[0., 1.]], dtype=torch.float32)
    c = torch.tensor([[2.], [-3.]], dtype=torch.float32)
    reference, dropped, restored = compare(x, c)
    print(torch.__version__, x.device)
    for name, value in [("source", reference), ("drop", dropped), ("restore", restored)]:
        print(name, tuple(value.shape), value.tolist())
    print("allclose without shape check", torch.allclose(reference, dropped))
    print("same shape", reference.shape == dropped.shape)
    assert reference.shape != dropped.shape
    assert restored.shape == reference.shape and torch.equal(restored, reference)
    restored[0, 0] = 9
    print("first column after one write", restored[:, 0].tolist())
    assert restored[1, 0] == -1

    # A row count of 1 can expand to 0. Keep the nonempty column axis.
    for m, r in [(2, 1), (2, 2), (0, 1), (1, 0), (0, 0)]:
        offsets = torch.arange(r, dtype=x.dtype).reshape(r, 1)
        reference, _, restored = compare(x.repeat(m, 1), offsets)
        assert restored.shape == reference.shape and torch.equal(restored, reference)
        print("rows", (m, r), "->", tuple(restored.shape))

    # Shape preservation alone cannot validate arithmetic at the FP32 boundary.
    reference, _, restored = compare(x, torch.tensor([[2**24]], dtype=x.dtype))
    print("rounding", reference.tolist(), restored.tolist())
    assert reference.shape == restored.shape and not torch.equal(reference, restored)


if __name__ == "__main__":
    run()
