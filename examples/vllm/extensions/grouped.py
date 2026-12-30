"""External, single-TP-rank Qwen3 loader with a grouped head layout."""

import torch
from vllm.model_executor.models.qwen3 import Qwen3ForCausalLM


class GroupedQwen(Qwen3ForCausalLM):
    fault = None

    def load_weights(self, weights):
        c = self.config
        k, h, d = c.num_key_value_heads, c.head_dim, c.hidden_size
        g = c.num_attention_heads // k
        self.restored = []

        def restore():
            for name, w in weights:
                if not name.endswith(".by_group.weight"):
                    yield name, w
                    continue
                assert tuple(w.shape) == (k, g + 2, h, d)
                stem = name.removesuffix("by_group.weight")
                self.restored.append(stem)
                q, key, value = w.split([g, 1, 1], dim=1)
                first = stem == "model.layers.0.self_attn."
                if first and self.fault == "swap":
                    key, value = value, key
                for tag, t in zip("qkv", (q, key, value)):
                    if first and tag == "k" and self.fault == "drop":
                        continue
                    yield stem + tag + "_proj.weight", t.reshape(-1, d)

        return super().load_weights(restore())


class SwappedQwen(GroupedQwen):
    fault = "swap"


class IncompleteQwen(GroupedQwen):
    fault = "drop"
