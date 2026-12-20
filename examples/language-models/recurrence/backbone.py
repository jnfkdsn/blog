"""Qwen3.5-0.8B only. One text sequence, FP32, no padding, no optional kernels.
All 24 blocks from a local safetensors file. State objects are never mutated on append.
"""
import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors import safe_open
from tokenizers import Tokenizer

REV = "2fc06364715b967f1860aea9cf38778875588b17"
SHARD = "model.safetensors-00001-of-00001.safetensors"
PROMPT = "甲住在杭州。乙住在苏州。甲住在"
IDS = [96927, 110675, 103735, 1710, 97753, 110675, 108618, 1710, 96927, 110675]


def inputs(folder):
    text = json.loads((folder / "config.json").read_text())["text_config"]
    assert text["layer_types"] == (["linear_attention"]*3 + ["full_attention"])*6
    tokenizer = Tokenizer.from_file(str(folder / "tokenizer.json"))
    assert tokenizer.encode(PROMPT, add_special_tokens=False).ids == IDS
    return tokenizer


def rms(x, w, offset=1.):
    return (x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-6)) * (w + offset)


def rotate(x, start):
    # All three position streams agree on pure text. Only the first 64 channels rotate.
    freq = 1. / (10_000_000. ** (torch.arange(32).float() / 32))
    angles = torch.arange(start, start+len(x))[:, None, None] * freq
    a, b = x[..., :32], x[..., 32:64]
    return torch.cat((a*angles.cos()-b*angles.sin(), a*angles.sin()+b*angles.cos(), x[..., 64:]), -1)


def attention(x, w, saved):
    start = 0 if saved is None else len(saved[0])
    q, gate = F.linear(x, w("q_proj")).view(-1, 8, 512).chunk(2, -1)
    k = F.linear(x, w("k_proj")).view(-1, 2, 256)
    v = F.linear(x, w("v_proj")).view(-1, 2, 256)
    q, k = rotate(rms(q, w("q_norm")), start), rotate(rms(k, w("k_norm")), start)
    if saved is not None:
        k, v = torch.cat((saved[0], k)), torch.cat((saved[1], v))
    score = torch.einsum("thd,shd->hts", q, k.repeat_interleave(4, dim=1)) / 16
    visible = torch.arange(len(k)) <= start + torch.arange(len(x))[:, None]
    p = score.masked_fill(~visible, -torch.inf).softmax(-1)
    heads = torch.einsum("hts,shd->thd", p, v.repeat_interleave(4, dim=1))
    return F.linear((heads * gate.sigmoid()).flatten(1), w("o_proj")), (k, v)


def recurrent(x, w, saved):
    # Save four raw projections for parity with the reference cache. Three old rows suffice.
    raw = F.linear(x, w("in_proj_qkv"))
    if saved is None:
        past = x.new_zeros(4, 6144)
        state = x.new_zeros(16, 128, 128)
    else:
        past, state = saved
    series = torch.cat([past, raw])
    taps = w("conv1d").squeeze(1)
    windows = series.unfold(0, 4, 1)[1:]
    local = F.silu((windows * taps).sum(-1))
    q, k, v = local.view(len(x), 3, 16, 128).unbind(1)
    q, k = [t * torch.rsqrt(t.square().sum(-1, keepdim=True) + 1e-6) for t in (q, k)]
    beta = F.linear(x, w("in_proj_b")).sigmoid()
    step = F.softplus(F.linear(x, w("in_proj_a")) + w("dt_bias", False))
    alpha = (-w("A_log", False).exp() * step).exp()
    rows = []
    for i in range(len(x)):
        old = alpha[i, :, None, None] * state
        pred = (k[i, :, :, None] * old).sum(1)
        error = beta[i, :, None] * (v[i] - pred)
        state = old + k[i, :, :, None] * error[:, None, :]
        rows.append(((q[i] / 128**.5)[:, :, None] * state).sum(1))
    z = F.linear(x, w("in_proj_z")).view(-1, 16, 128)
    heads = rms(torch.stack(rows), w("norm"), offset=0.) * F.silu(z)
    return F.linear(heads.flatten(1), w("out_proj")), (series[-4:].clone(), state)


def forward(file, ids, history=None):
    def tensor(name):
        return file.get_tensor("model.language_model." + name).float()
    emb = file.get_tensor("model.language_model.embed_tokens.weight")
    x = emb[ids].float()
    cache, layers = [], []
    for i in range(24):
        def load(s):
            return tensor(f"layers.{i}." + s)
        full = (i % 4 == 3)
        def weight(s, suffix=True):
            prefix = "self_attn." if full else "linear_attn."
            return load(prefix + s + (".weight" if suffix else ""))
        norm = rms(x, load("input_layernorm.weight"))
        read = attention if full else recurrent
        mix, saved = read(norm, weight, None if history is None else history[i])
        cache.append(saved)
        x = x + mix
        h = rms(x, load("post_attention_layernorm.weight"))
        gate = F.silu(F.linear(h, load("mlp.gate_proj.weight")))
        x = x + F.linear(gate * F.linear(h, load("mlp.up_proj.weight")), load("mlp.down_proj.weight"))
        layers.append(x)
    return F.linear(rms(x, tensor("norm.weight")), emb.float()), cache, layers


def tv(a, b):
    return .5 * (a.double().softmax(-1) - b.double().softmax(-1)).abs().sum(-1)


def diff(x, y):
    assert x.shape == y.shape and torch.isfinite(x).all() and torch.isfinite(y).all()
    return (x-y).abs().max().item()


def show(tokenizer, row):
    top = row.topk(3).indices
    p = row.double().softmax(0)
    return [(int(i), tokenizer.decode([int(i)]), round(float(p[i]), 6)) for i in top]


@torch.inference_mode()
def run(folder):
    torch.set_num_threads(4)
    tokenizer = inputs(folder)
    print("prompt", PROMPT, IDS, "next after 8 / 10")
    with safe_open(str(folder / SHARD), framework="pt") as file:
        y, cache, layers = forward(file, IDS)
        print(show(tokenizer, y[7]))
        print(show(tokenizer, y[-1]))
        print("cache slots in layers 0 and 3", [[list(z.shape) for z in cache[i]] for i in (0, 3)])
        _, prefix, _ = forward(file, IDS[:8])
        for drop in ("none", "conv", "matrix", "both"):
            state = prefix.copy()
            for i, (past, s) in enumerate(prefix):
                if i % 4 != 3:
                    state[i] = (torch.zeros_like(past) if drop in ("conv", "both") else past,
                                torch.zeros_like(s) if drop in ("matrix", "both") else s)
            z, after, path = forward(file, IDS[8:], state)
            delta = [diff(a[-2:], b) for a, b in zip(layers, path)]
            print(drop, "block 0 / 3 / 23 max", [f"{delta[j]:.6g}" for j in (0, 3, 23)],
                  "logits max", f"{diff(y[8:], z):.6g}", "TV", [f"{d:.6g}" for d in tv(y[8:],z)],
                  "last top", z[-1].argmax().item())
            if drop == "none":
                assert max(tv(y[8:],z)) < .001
                print("max cache errors by kind", [max(diff(cache[i][part], after[i][part])
                      for i in range(24) if (i%4 == 3) == full) for full in (False, True) for part in (0,1)])
            else:
                assert delta[0] > 1e-4
        # A second branch reuses the *same* snapshot. The first branch never overwrote it.
        branch = [97753, 110675]
        fresh = forward(file, IDS[:8]+branch)[0][-1]
        z = forward(file, branch, prefix)[0][-1]
        print("second branch", tokenizer.decode(branch), show(tokenizer, z), "TV", float(tv(fresh,z)))
        assert tv(fresh,z) < .001


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    run(parser.parse_args().model)
