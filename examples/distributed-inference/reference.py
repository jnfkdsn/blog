"""Single process. Always recompute the entire prefix with dense weights."""

import hashlib
import json
from pathlib import Path
import sys
import torch
from torch.nn import functional as F

from run import PROMPT, TEXT, save
from weights import small_weights, SMALL


def fixture():
    w = dict(small_weights())
    c = SMALL
    d = c.dim

    def norm(x, weight):
        return F.rms_norm(x, (len(weight),), weight, 1e-6)

    def dense(ids):
        x = w["embed_tokens"][ids]
        outputs = {"embedding": x}
        angles = torch.outer(
            torch.arange(len(ids), dtype=torch.float32),
            c.theta ** (-torch.arange(d // 2).float() / (d // 2)),
        )
        phase = torch.polar(torch.ones_like(angles), angles)[:, None, :]

        def rotate(x):
            a, b = x.chunk(2, dim=-1)
            result = torch.complex(a, b) * phase
            return torch.cat([result.real, result.imag], dim=-1)

        for i in range(c.layers):

            def param(k):
                return w[f"layers.{i}." + k]

            h = norm(x, param("input_layernorm"))

            def project(k):
                z = (h @ param(f"self_attn.{k}_proj").T).view(len(ids), -1, d)
                return z if k == "v" else rotate(norm(z, param(f"self_attn.{k}_norm")))

            q, k, v = map(project, ["q", "k", "v"])
            outputs[f"kv{i}"] = torch.stack([k, v], dim=2)
            group = torch.arange(c.q_heads) // (c.q_heads // c.kv_heads)
            z = F.scaled_dot_product_attention(
                q.transpose(0, 1),
                k[:, group].transpose(0, 1),
                v[:, group].transpose(0, 1),
                is_causal=True,
            )
            x = x + z.transpose(0, 1).flatten(1) @ param("self_attn.o_proj").T
            outputs[f"attn{i}"] = x
            h = norm(x, param("post_attention_layernorm"))
            a = h @ param("mlp.gate_proj").T
            b = h @ param("mlp.up_proj").T
            x = x + ((a * a.sigmoid()) * b) @ param("mlp.down_proj").T
            outputs[f"out{i}"] = x
        outputs["logits"] = norm(x, w["norm"])[-1] @ w["embed_tokens"].T
        return outputs

    return dense


def huggingface(path, meta):
    import transformers
    from transformers import AutoTokenizer, AutoModelForCausalLM

    with (path / "model.safetensors").open("rb") as f:
        meta["sha256"] = hashlib.file_digest(f, "sha256").hexdigest()
    meta["transformers"] = transformers.__version__
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    if tokenizer.encode(TEXT, add_special_tokens=False) != PROMPT:
        raise ValueError("unexpected tokenizer for the example prompt")
    model = AutoModelForCausalLM.from_pretrained(
        path, local_files_only=True, attn_implementation="eager", dtype=torch.float32
    ).eval()
    outputs = {}

    def tap(name):
        def hook(module, args, result):
            outputs[name] = result[0]

        return hook

    def before(name):
        def hook(module, args):
            outputs[name] = args[0][0]

        return hook

    model.model.embed_tokens.register_forward_hook(tap("embedding"))
    for i, layer in enumerate(model.model.layers):
        layer.post_attention_layernorm.register_forward_pre_hook(before(f"attn{i}"))
        layer.register_forward_hook(tap(f"out{i}"))

    def dense(ids):
        outputs.clear()
        res = model(ids[None, :], use_cache=True, logits_to_keep=1)
        for i, layer in enumerate(res.cache.layers):
            k, v = layer.keys[0].transpose(0, 1), layer.values[0].transpose(0, 1)
            outputs[f"kv{i}"] = torch.stack((k, v), dim=2)
        outputs["logits"] = res.logits[0, -1]
        return outputs

    return dense


@torch.no_grad()
def main(root, model):
    cfg = json.loads((root / "request.json").read_text())
    meta = dict(
        tokens=[], torch=str(torch.__version__), commit=torch.version.git_version
    )
    forward = huggingface(Path(model), meta) if model else fixture()
    for i in range(cfg["steps"]):
        trace = forward(torch.tensor(cfg["prompt"] + meta["tokens"]))
        meta["tokens"].append(int(trace["logits"].argmax()))
        torch.save(trace, root / f"ref-{i}.pt")
    save(root / "teacher.json", meta)


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2])
