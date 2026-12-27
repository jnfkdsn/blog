"""Qwen/Qwen3.5-2B, first linear mixer only. No model code is fetched or executed."""

import argparse
import json
from pathlib import Path

import torch
from safetensors import safe_open
from tokenizers import Tokenizer
import transformers
from transformers import DynamicCache, Qwen3_5TextConfig
from transformers.models.qwen3_5 import modeling_qwen3_5 as impl
import fla
from fla.ops.gated_delta_rule import chunk_gated_delta_rule, fused_recurrent_gated_delta_rule
from device import device


def model(path):
    cfg = Qwen3_5TextConfig.from_dict(json.loads((path / "config.json").read_text())["text_config"])
    tok = Tokenizer.from_file(str(path / "tokenizer.json"))
    text = (
        "雪停了，沿河的树上还有冰。天黑以前，我们要把信送到山那边的村子。"
        "船在码头等了一个下午，直到最后一位乘客登船。"
    )
    ids = tok.encode(text * 6, add_special_tokens=False).ids[:133]
    assert len(ids) == 133
    root = "model.language_model."
    sub = root + "layers.0.linear_attn."
    mixer = impl.Qwen3_5GatedDeltaNet(cfg, 0)
    # Keep convolution and final normalization fixed, only switch the recurrent operator.
    mixer.norm = impl.Qwen3_5RMSNormGated(mixer.head_v_dim, eps=cfg.rms_norm_eps)
    mixer.causal_conv1d_fn = None
    mixer.causal_conv1d_update = impl.torch_causal_conv1d_update
    norm = impl.Qwen3_5RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
    with safe_open(path / "model.safetensors-00001-of-00001.safetensors", framework="pt") as f:
        vecs = f.get_slice(root + "embed_tokens.weight")
        words = torch.stack([vecs[i : i + 1] for i in ids], dim=1)
        norm.load_state_dict({"weight": f.get_tensor(root + "layers.0.input_layernorm.weight")})
        mixer.load_state_dict({k[len(sub) :]: f.get_tensor(k) for k in f.keys() if k.startswith(sub)})
    x = norm.cuda().bfloat16()(words.cuda().bfloat16())
    return mixer.cuda().bfloat16().eval(), cfg, x, ids


def save(layer):
    return (layer.conv_states.clone(), layer.recurrent_states.clone())


def err(a, b):
    return float((a.float() - b.float()).norm() / b.float().norm().clamp_min(1e-20))


@torch.inference_mode()
def run(path):
    rec = dict(device=device(1600), fla=fla.__version__, transformers=transformers.__version__)
    m, cfg, x, rec["ids"] = model(path)

    def use_fla(on):
        m.chunk_gated_delta_rule = chunk_gated_delta_rule if on else impl.torch_chunk_gated_delta_rule
        m.recurrent_gated_delta_rule = (
            fused_recurrent_gated_delta_rule if on else impl.torch_recurrent_gated_delta_rule
        )

    def empty():
        return DynamicCache(config=cfg)

    def finish(cache, rows):
        y = m(rows, cache)
        c, h = save(cache.layers[0])
        more = [m(x[:, i : i + 1], cache) for i in range(129, 133)]
        return (y, c, h, *more, *save(cache.layers[0]))

    def compare(test, ref):
        names = [
            "outputs",
            "conv",
            "state",
            "next1",
            "next2",
            "next3",
            "next4",
            "conv133",
            "state133",
        ]
        return {k: err(a, b) for k, a, b in zip(names, test, ref, strict=True)}

    use_fla(True)
    full = finish(empty(), x[:, :129])
    whole = m.in_proj_qkv(x[:, :129]).transpose(1, 2)
    assert torch.equal(whole[:, :, -4:], full[1])
    use_fla(False)
    rec["torch_vs_fla"] = compare(finish(empty(), x[:, :129]), full)
    use_fla(True)
    for cut in (37, 64):
        cache = empty()
        first = m(x[:, :cut], cache)
        c, h = save(cache.layers[0])
        rec["cache"] = [[list(t.shape), str(t.dtype), t.nbytes] for t in (c, h)]
        target = (full[0][:, cut:], *full[1:])
        cont = finish(cache, x[:, cut:129])
        report = {"before": err(first, full[0][:, :cut]), "split": compare(cont, target)}
        # Hold the normalized input fixed, change the GEMM row count.
        projected = m.in_proj_qkv(x[:, cut:129]).transpose(1, 2)
        assert torch.equal(projected[:, :, -4:], cont[1])
        report["projection"] = err(projected, whole[:, :, cut:])
        for which in ("both", "lost_conv", "lost_state", "oldest_zero"):
            new = empty()
            buf = c.clone()
            if which == "lost_conv":
                buf.zero_()
            if which == "oldest_zero":
                buf[:, :, 0] = 0
            new.update_conv_state(buf, 0)
            new.update_recurrent_state(torch.zeros_like(h) if which == "lost_state" else h.clone(), 0)
            restored = finish(new, x[:, cut:129])
            report[which] = compare(restored, cont)
            report[which]["first_four"] = [err(restored[0][:, j], cont[0][:, j]) for j in range(4)]
        for tag in ("both", "oldest_zero"):
            assert all(not any(v) if isinstance(v, list) else v == 0 for v in report[tag].values())
        assert min(report[t]["outputs"] for t in ("lost_conv", "lost_state")) > 0
        rec[str(cut)] = report
    print(json.dumps(rec, indent=2, allow_nan=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("model", type=Path)
    run(p.parse_args().model)
