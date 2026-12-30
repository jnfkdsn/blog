"""The only two supported models. Mathematical output features are file rows."""

from dataclasses import dataclass
import json
import math

import torch


@dataclass(frozen=True)
class Shape:
    layers: int
    width: int
    ffn: int
    q_heads: int
    kv_heads: int
    dim: int
    vocab: int
    theta: int


SMALL = Shape(2, 8, 12, 8, 4, 4, 17, 10000)
QWEN = Shape(28, 1024, 3072, 16, 8, 128, 151936, 1000000)


def specification(c):
    """name -> (expected global shape, split axis), None means replicated."""
    h, d = c.width, c.dim
    yield "embed_tokens", (c.vocab, h), 0
    yield "norm", (h,), None
    for i in range(c.layers):
        base = f"layers.{i}."
        yield base + "input_layernorm", (h,), None
        yield base + "post_attention_layernorm", (h,), None
        attn = base + "self_attn."
        for name in ("q", "k", "v"):
            count = c.q_heads if name == "q" else c.kv_heads
            yield attn + name + "_proj", (d * count, h), 0
        yield attn + "q_norm", (d,), None
        yield attn + "k_norm", (d,), None
        yield attn + "o_proj", (h, c.q_heads * d), 1
        yield base + "mlp.gate_proj", (c.ffn, h), 0
        yield base + "mlp.up_proj", (c.ffn, h), 0
        yield base + "mlp.down_proj", (h, c.ffn), 1


def interval(n, rank, cut=None):
    mid = cut if cut is not None else (n + 1) // 2
    return (0, mid) if rank == 0 else (mid, n)


def small_weights():
    # A reproducible fixture, not a pretrained language model.
    rng = torch.Generator().manual_seed(731)
    for name, dims, axis in specification(SMALL):
        value = torch.randn(dims, generator=rng)
        yield name, 1 + 0.2 * value if axis is None else value / math.sqrt(dims[1])


def check_config(path):
    cfg = json.loads((path / "config.json").read_text(encoding="utf8"))
    c = QWEN
    required = dict(
        model_type="qwen3",
        hidden_size=c.width,
        intermediate_size=c.ffn,
        num_attention_heads=c.q_heads,
        num_key_value_heads=c.kv_heads,
        head_dim=c.dim,
        num_hidden_layers=c.layers,
        vocab_size=c.vocab,
        tie_word_embeddings=True,
        rms_norm_eps=1e-6,
        rope_theta=c.theta,
        hidden_act="silu",
        attention_bias=False,
        use_sliding_window=False,
    )
    for k, v in required.items():
        if cfg.get(k) != v:
            raise ValueError(f"{k}: require {v!r}, got {cfg.get(k)!r}")
    if cfg.get("rope_scaling") is not None:
        raise ValueError("this example does not implement RoPE scaling")


def validate(f):
    name = "model.embed_tokens.weight"
    head = "lm_head.weight"
    expected = {"model." + k + ".weight" for k, _, _ in specification(QWEN)}
    keys = set(f.keys())
    if (keys - {head}) != expected:
        raise ValueError(f"unexpected checkpoint: {(keys - {head}) ^ expected}")
    if head not in keys:
        return "one"
    a, b = f.get_slice(name), f.get_slice(head)
    if a.get_shape() != b.get_shape():
        raise ValueError("different vocabulary shapes")
    for start in range(0, QWEN.vocab, 4096):
        s = slice(start, start + 4096)
        x, y = a[s], b[s]
        if x.dtype != y.dtype or not torch.equal(x, y):
            raise ValueError("cannot share different input/output weights")
    return "equal"


def load(path, rank, cut, *, layers=None):
    """Read the local part of each real weight. Convert BF16 -> FP32 after slicing."""
    c = QWEN if path else SMALL
    weights = {}

    def take(name, dims, axis, value):
        if (
            layers is not None
            and name.startswith("layers.")
            and int(name.split(".")[1]) not in layers
        ):
            return
        shape = list(dims)
        if axis is not None:
            lo, hi = interval(shape[axis], rank, cut if ".mlp." in name else None)
            value = value[lo:hi] if axis == 0 else value[:, lo:hi]
            shape[axis] = hi - lo
        if list(value.shape) != shape:
            raise ValueError(f"wrong local shape for {name}")
        # For the small fixture also avoid keeping the parent tensor's storage.
        weights[name] = value.to(
            dtype=torch.float32, copy=True, memory_format=torch.contiguous_format
        )

    if not path:
        for (key, shape, axis), (k, x) in zip(
            specification(c), small_weights(), strict=True
        ):
            assert key == k
            take(k, shape, axis, x)
        return weights, "one"
    from safetensors import safe_open

    check_config(path)
    with safe_open(path / "model.safetensors", framework="pt", device="cpu") as f:
        shared = validate(f)
        for key, shape, axis in specification(c):
            k = "model." + key + ".weight"
            view = f.get_slice(k)
            if view.get_shape() != list(shape) or view.get_dtype() != "BF16":
                raise ValueError(f"wrong file shape/dtype for {key}")
            take(key, shape, axis, view if axis is not None else f.get_tensor(k))
    return weights, shared
