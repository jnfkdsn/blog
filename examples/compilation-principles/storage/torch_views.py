"""Observe metadata and writes on plain PyTorch CPU tensors."""

import torch


def show(name, x, base):
    same = x.untyped_storage().data_ptr() == base.untyped_storage().data_ptr()
    displacement = x.data_ptr() - base.data_ptr() if same else None
    print(
        name,
        tuple(x.shape),
        x.stride(),
        "offset",
        x.storage_offset(),
        "contiguous",
        x.is_contiguous(),
        "same storage",
        same,
        "byte delta",
        displacement,
    )


if __name__ == "__main__":
    print(torch.__version__)
    z = torch.arange(24, dtype=torch.float32).reshape(4, 6)
    a, b = z[:, 1::2], z[1::2, 1:5].T
    saved, flat = a.contiguous(), a.view(-1)
    for name, v in [
        ("Z", z),
        ("A", a),
        ("B", b),
        ("packed", saved),
        ("flat", flat),
        ("broadcast", z[:1, :3].expand(4, 3)),
    ]:
        show(name, v, z)
    b[2, 1] = 99
    assert z[3, 3] == a[3, 1] == flat[10] == 99 and saved[3, 1] == 21
    print("after B write", a[3, 1].item(), flat[10].item(), saved[3, 1].item())
    try:
        b.view(-1)
    except RuntimeError:
        print("B.view(-1) rejected")
    else:
        raise AssertionError("B is not a single arithmetic progression")
    show("B.reshape", b.reshape(-1), z)
    assert z.contiguous() is z
    x = torch.arange(51, dtype=torch.float32).reshape(3, 17)
    f = x.T.contiguous().T
    assert torch.equal(x, f) and x.stride() == (17, 1) and f.stride() == (1, 3)
    for v in (x, f):
        i, j = 1, 2
        offset = (v[i, j].data_ptr() - v.data_ptr()) // v.element_size()
        print(
            v.stride(),
            "index",
            offset,
            "logical",
            v[i, j].item(),
            "packed assumption",
            v.view(-1)[i * 17 + j].item() if v is x else v.T.view(-1)[i * 17 + j].item(),
        )
