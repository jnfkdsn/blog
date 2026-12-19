"""Collect Qwen3-30B-A3B layer 0 routing on CPU, up to (not through) the experts.

Pass the local snapshot containing config.json, tokenizer.json, the weights
index and the first safetensors shard. Map the shard read-only, not the model.
"""

import argparse
import json
from pathlib import Path
import torch
import transformers
from safetensors import safe_open
from tokenizers import Tokenizer
from transformers import DynamicCache
from transformers.models.qwen3_moe.modeling_qwen3_moe import (
    Qwen3MoeAttention,
    Qwen3MoeConfig,
    Qwen3MoeRMSNorm,
    Qwen3MoeRotaryEmbedding,
)

SOURCES = {
    "code": (
        "def f(x):\n    if x < 2:\n        return x\n    a, b = 0, 1\n"
        "    for i in range(x):\n        a, b = b, a + b\n    return a\n"
    ),
    "story": (
        "The first time I came to the city I was a boy of ten. I went back to the house "
        "on the other side of the road. It was still there, but no one was in it. "
        "On the way home I found a book in the water. I could see my name on the first "
        "page. How could that be?\n"
    ),
}
REVISION = "ad44e777bcd18fa416d9da3bd8f70d33ebb85d39"


@torch.inference_mode()
def probe(folder, tensor):
    torch.set_num_threads(2)
    cfg = Qwen3MoeConfig.from_json_file(str(folder / "config.json"))
    cfg._attn_implementation = "eager"
    tok = Tokenizer.from_file(str(folder / "tokenizer.json"))
    attn = Qwen3MoeAttention(cfg, layer_idx=0).eval()
    rot = Qwen3MoeRotaryEmbedding(cfg)
    before, after = [
        Qwen3MoeRMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps) for _ in range(2)
    ]
    for name, mod in (
        ("self_attn", attn),
        ("input_layernorm", before),
        ("post_attention_layernorm", after),
    ):
        mod.load_state_dict(
            {k: tensor("model.layers.0." + name + "." + k) for k in mod.state_dict()}
        )
    gate = tensor("model.layers.0.mlp.gate.weight").float()
    embed = tensor("model.embed_tokens.weight")

    def run(ids, width):
        # Absolute positions and the previously written keys stay visible across chunks.
        scores = []
        cache = DynamicCache()
        for start in range(0, len(ids), width):
            x = embed[ids[start : start + width]].float()[None]
            pos = torch.arange(start, start + x.shape[1])
            mask = torch.zeros(len(pos), start + len(pos))
            mask[torch.arange(mask.shape[-1])[None, :] > pos[:, None]] = -torch.inf
            out, _ = attn(
                before(x),
                rot(x, pos[None]),
                mask[None, None],
                past_key_values=cache,
                cache_position=pos,
            )
            scores.append(torch.nn.functional.linear(after(x + out), gate)[0])
        return torch.softmax(torch.cat(scores), dim=-1).topk(
            cfg.num_experts_per_tok, dim=-1
        )

    result = dict(
        revision=REVISION,
        torch=torch.__version__,
        transformers=transformers.__version__,
        precision="CPU float32 from bfloat16",
        experts=cfg.num_experts,
        k=cfg.num_experts_per_tok,
        requests={},
    )
    for label, text in SOURCES.items():
        ids = tok.encode(text, add_special_tokens=False).ids
        prob, idx = run(ids, len(ids))
        part, other = run(ids, 16)
        result["requests"][label] = dict(
            text=text,
            ids=ids,
            routes=idx.tolist(),
            weights=(prob / prob.sum(-1, keepdim=True)).tolist(),
            chunk16=other.tolist(),
            max_sorted_probability_delta=(prob - part).abs().max().item(),
            changed_sets=sum(
                set(a) != set(b) for a, b in zip(idx.tolist(), other.tolist())
            ),
        )
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    a = p.parse_args()
    manifest = json.loads((a.folder / "model.safetensors.index.json").read_text())[
        "weight_map"
    ]
    with safe_open(
        a.folder / manifest["model.embed_tokens.weight"], framework="pt", device="cpu"
    ) as shard:
        print(json.dumps(probe(a.folder, shard.get_tensor), ensure_ascii=False))
