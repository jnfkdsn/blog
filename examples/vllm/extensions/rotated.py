"""Tutorial architecture for Qwen3-0.6B, vLLM 0.36.0, single rank and eager only."""

from torch import nn
from vllm.model_executor.models.qwen3 import (
    LogitsProcessor,
    ParallelLMHead,
    Qwen3Attention,
    Qwen3MLP,
    Qwen3Model,
    RMSNorm,
)
from vllm.model_executor.models.utils import AutoWeightsLoader, maybe_prefix


class RotateFirst(Qwen3Attention):
    def forward(self, positions, hidden_states):
        fused, _ = self.qkv_proj(hidden_states)
        q, k, v = fused.split((self.q_size, self.kv_size, self.kv_size), -1)

        def by_head(x, norm):
            return norm(x.unflatten(-1, (-1, self.head_dim))).flatten(-2)

        # RoPE may write to its arguments. Do not reuse the unrotated views.
        q, k = self.rotary_emb(positions, q, k)
        q = by_head(q, self.q_norm)
        k = by_head(k, self.k_norm)
        heads = self.attn(q, k, v)
        return self.o_proj(heads)[0]


class Decoder(nn.Module):
    def __init__(self, config, cache_config, quant_config, prefix):
        super().__init__()
        c = config
        index = int(prefix.rsplit(".", 1)[1])
        attention = RotateFirst if index in c.rotate_first_layers else Qwen3Attention
        self.self_attn = attention(
            hidden_size=c.hidden_size,
            num_heads=c.num_attention_heads,
            num_kv_heads=c.num_key_value_heads,
            head_dim=c.head_dim,
            rope_parameters=c.rope_parameters,
            max_position=c.max_position_embeddings,
            rms_norm_eps=c.rms_norm_eps,
            cache_config=cache_config,
            prefix=prefix + ".self_attn",
        )
        self.input_layernorm = RMSNorm(c.hidden_size, eps=c.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(c.hidden_size, eps=c.rms_norm_eps)
        self.mlp = Qwen3MLP(
            c.hidden_size, c.intermediate_size, c.hidden_act, prefix=prefix + ".mlp"
        )

    def forward(self, positions, hidden_states, residual):
        if residual is None:
            residual = hidden_states
            x = self.input_layernorm(hidden_states)
        else:
            x, residual = self.input_layernorm(hidden_states, residual)
        update = self.self_attn(positions, x)
        x, residual = self.post_attention_layernorm(update, residual)
        return self.mlp(x), residual


class Body(Qwen3Model):
    decoder_layer_type = Decoder


class RotatedLM(nn.Module):
    packed_modules_mapping = dict(
        qkv_proj=["q_proj", "k_proj", "v_proj"], gate_up_proj=["gate_proj", "up_proj"]
    )

    def __init__(self, *, vllm_config, prefix=""):
        super().__init__()
        self.config = c = vllm_config.model_config.hf_config.get_text_config()
        if (
            vllm_config.parallel_config.world_size != 1
            or vllm_config.quant_config
            or c.attention_bias
            or c.sliding_window
            or list(c.rotate_first_layers) != [0]
            or not getattr(c, "qk_norm", True)
            or getattr(c, "is_causal", True) is False
        ):
            raise ValueError(
                "Unsupported variant",
                vllm_config.parallel_config.world_size,
                vllm_config.quant_config,
                c.tie_word_embeddings,
                c.attention_bias,
                c.sliding_window,
                c.rotate_first_layers,
                getattr(c, "qk_norm", True),
                getattr(c, "is_causal", True),
            )
        self.model = Body(vllm_config=vllm_config, prefix=maybe_prefix(prefix, "model"))
        self.lm_head = ParallelLMHead(
            c.vocab_size, c.hidden_size, prefix=maybe_prefix(prefix, "lm_head")
        )
        if c.tie_word_embeddings:
            self.lm_head = self.lm_head.tie_weights(self.model.embed_tokens)
        self.logits_processor = LogitsProcessor(c.vocab_size)

    def embed_input_ids(self, input_ids):
        return self.model.embed_input_ids(input_ids)

    def forward(
        self, input_ids, positions, intermediate_tensors=None, inputs_embeds=None
    ):
        return self.model(input_ids, positions, intermediate_tensors, inputs_embeds)

    def compute_logits(self, hidden_states):
        return self.logits_processor(self.lm_head, hidden_states)

    def load_weights(self, weights):
        return AutoWeightsLoader(self).load_weights(weights)
