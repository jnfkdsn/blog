"""Compare *every* computed key and value and the requested score vectors."""

import torch


def error(a, b, label, atol=1e-12, rtol=0.0):
    if not (torch.isfinite(a).all() and torch.isfinite(b).all()):
        raise ValueError(f"non-finite {label}")
    torch.testing.assert_close(a, b, atol=atol, rtol=rtol, msg=lambda msg: f"{label}: {msg}")
    return float((a - b).abs().max())


def cache_error(actual, expected, **tol):
    return max(
        error(x, y, f"layer {layer} {key}", **tol)
        for layer, (pair, ref) in enumerate(zip(actual, expected, strict=True))
        for key, x, y in zip("KV", pair, ref, strict=True)
    )
