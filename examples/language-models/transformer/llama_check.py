"""Map the local decoder to Transformers' LlamaForCausalLM. CPU only."""
import json
from pathlib import Path

import torch
import transformers
from transformers import LlamaConfig, LlamaForCausalLM
from transformers.models.llama.modeling_llama import apply_rotary_pos_emb
from decoder import Decoder, D, FF, HEADS, EPS, VOCAB, data


def split_pairs(w):
    # (a0,b0,a1,b1) -> (a0,a1,b0,b1) independently for each head
    return w.reshape(HEADS, D//HEADS//2, 2, D).transpose(1, 2).reshape_as(w)


def copy(src, dst, convert):
    dst.model.embed_tokens.weight.copy_(src.embedding.weight)
    dst.lm_head.weight.copy_(src.head.weight)
    dst.model.norm.weight.copy_(src.gain)
    for block, layer in zip(src.blocks, dst.model.layers, strict=True):
        layer.input_layernorm.weight.copy_(block.n1)
        layer.post_attention_layernorm.weight.copy_(block.n2)
        for name in ("q", "k", "v", "o", "up", "gate", "down"):
            module = layer.self_attn if name in ("q", "k", "v", "o") else layer.mlp
            w = getattr(block, name).weight
            if convert and name in ("q", "k"):
                w = split_pairs(w)
            getattr(module, name+"_proj").weight.copy_(w)


@torch.no_grad()
def main():
    torch.set_num_threads(1)
    path = Path(__file__).parent / "results/state.json"
    source = Decoder().eval()
    source.load_state_dict({k: torch.tensor(v) for k, v in json.loads(path.read_text()).items()})
    cfg = LlamaConfig(vocab_size=len(VOCAB), hidden_size=D, intermediate_size=FF,
                      num_hidden_layers=2, num_attention_heads=HEADS, num_key_value_heads=HEADS,
                      head_dim=D//HEADS, max_position_embeddings=32, rms_norm_eps=EPS,
                      rope_parameters={"rope_type": "default", "rope_theta": 10000.},
                      hidden_act="silu", attention_bias=False, mlp_bias=False,
                      tie_word_embeddings=False, use_cache=False, attn_implementation="eager")
    dest = LlamaForCausalLM(cfg).eval()
    tokens = torch.tensor(list(data()))[:, :-1]
    log = []
    expected = source(tokens, log=log)
    print("transformers", transformers.__version__, "torch", torch.__version__,
          cfg._attn_implementation, "CPU", expected.dtype, list(expected.shape))
    for convert in (False, True):
        copy(source, dest, convert)
        actual = dest(tokens, output_hidden_states=True, output_attentions=True)
        # Reconstruct the first query inside this implementation. Direct row
        # comparisons need the same coordinate order, both before and after RoPE.
        layer = dest.model.layers[0]
        u = layer.input_layernorm(actual.hidden_states[0])
        dim = D//HEADS
        def heads(y):
            return y.view(len(tokens), -1, HEADS, dim).transpose(1, 2)
        def coordinates(q):
            return q[..., [0, 2, 1, 3]] if convert else q
        q = heads(layer.self_attn.q_proj(u))
        k = heads(layer.self_attn.k_proj(u))
        pos = torch.arange(tokens.size(1))[None, :]
        cos, sin = dest.model.rotary_emb(u, pos)
        qr, kr = apply_rotary_pos_emb(q, k, cos, sin)
        mask = torch.ones(tokens.size(1), tokens.size(1), dtype=torch.bool).tril()
        scores = (qr @ kr.transpose(-1, -2)) / dim**0.5
        weights = scores.masked_fill(~mask, -torch.inf).softmax(-1)
        torch.testing.assert_close(weights, actual.attentions[0])
        before = coordinates(heads(source.blocks[0].q(log[0]["norm"])))
        after = coordinates(log[0]["q"])
        print("first layer max errors: normalized input", (u-log[0]["norm"]).abs().max().item(),
              "Q before", (q-before).abs().max().item(), "Q after", (qr-after).abs().max().item(),
              "attention", (weights-log[0]["weights"]).abs().max().item())
        print("correct colors", int((actual.logits[:, 7].argmax(-1)==tokens[:, 8]).sum()))
        torch.testing.assert_close(q, before)
        if convert:
            torch.testing.assert_close(qr, after)
            torch.testing.assert_close(weights, log[0]["weights"])
        else:
            assert (weights-log[0]["weights"]).abs().max().item() > .1
        delta = (actual.logits-expected).abs()
        print("convert", convert, "embedding", (actual.hidden_states[0]-log[0]["x"]).abs().max().item(),
              "block1", (actual.hidden_states[1]-log[0]["out"]).abs().max().item(),
              "logits", delta.max().item())
        if convert:
            torch.testing.assert_close(actual.logits, expected, atol=5e-5, rtol=5e-5)
        else:
            assert delta.max() > 0.1


if __name__ == "__main__":
    main()
