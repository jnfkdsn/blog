"""One Qwen3 forward over groups of equal-length segments, with contiguous or paged KV.

A group owns its cache. A call explicitly supplies the input interval [start, end).
Repeating that call overwrites the same suffix and never advances an implicit cursor.
"""

from dataclasses import dataclass

import torch
from torch.nn import functional as F
from torch.nn.attention.bias import causal_lower_right
from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb


@dataclass
class Group:
    ids: torch.Tensor  # [requests, history + new]
    store: torch.Tensor  # [layers, K or V, requests, kv heads, positions, width]

    @classmethod
    def allocate(cls, net, ids):
        c = net.config
        b, length = ids.shape
        cache = net.model.embed_tokens.weight.new_empty(
            (c.num_hidden_layers, 2, b, c.num_key_value_heads, length, c.head_dim)
        )
        return cls(ids, cache)


def attend(group, layer, start, end, query, key, value):
    b = len(group.ids)
    q = end - start

    def heads(x):
        return x.reshape(b, q, *x.shape[1:]).transpose(1, 2)

    keys, values = group.store[layer].unbind()
    keys[:, :, start:end].copy_(heads(key))
    values[:, :, start:end].copy_(heads(value))
    # With one query every supplied key is visible. A chunk after a prefix
    # has a right-aligned triangle; a square prefill uses the causal flag.
    bias = causal_lower_right(q, end) if start and q > 1 else None
    y = F.scaled_dot_product_attention(
        heads(query),
        keys[:, :, :end],
        values[:, :, :end],
        is_causal=(start == 0 and q > 1),
        attn_mask=bias,
        enable_gqa=True,
    )
    return y.transpose(1, 2).reshape(b * q, -1)


class Forward:
    """Build descriptors outside timing. Flatten linear layers across groups."""

    def __init__(self, segments, projection="last", *, paged=None):
        self.paged = paged
        self.segments = segments
        self.sizes = [len(g.ids) * (end - start) for g, start, end in segments]
        self.ids = torch.cat(
            [g.ids[:, start:end].flatten() for g, start, end in segments]
        )
        self.pos = torch.cat(
            [
                torch.arange(start, end, device=g.ids.device).repeat(len(g.ids))
                for g, start, end in segments
            ]
        )[None, :]
        self.project = projection
        if projection == "last":
            rows, base = [], 0
            for (g, start, end), size in zip(segments, self.sizes):
                rows.extend(range(base + end - start - 1, base + size, end - start))
                base += size
            self.take = torch.tensor(rows, device=self.ids.device)
        elif isinstance(projection, tuple):
            # Absolute batch rows selected by the scheduler. A middle chunk
            # may need one prompt score, or no vocabulary projection at all.
            if any(i < 0 or i >= len(self.ids) for i in projection):
                raise IndexError("projection outside this batch")
            self.project = "last" if projection else "none"
            self.take = torch.tensor(
                projection, device=self.ids.device, dtype=torch.long
            )
        elif projection not in ("all", "none"):
            raise ValueError(projection)

    def __call__(self, net):
        model = net.model
        x = model.embed_tokens(self.ids)
        cos, sin = model.rotary_emb(x, self.pos)
        width = net.config.head_dim
        for i, block in enumerate(model.layers):
            z = block.input_layernorm(x)
            a = block.self_attn
            shape = (len(z), -1, width)
            q = a.q_norm(a.q_proj(z).view(shape))
            k = a.k_norm(a.k_proj(z).view(shape))
            v = a.v_proj(z).view(shape)
            q, k = apply_rotary_pos_emb(q, k, cos[0], sin[0], unsqueeze_dim=1)
            if self.paged is None:
                parts = [
                    attend(g, i, start, end, qi, ki, vi)
                    for (g, start, end), qi, ki, vi in zip(
                        self.segments,
                        q.split(self.sizes),
                        k.split(self.sizes),
                        v.split(self.sizes),
                    )
                ]
                y = torch.cat(parts) if len(parts) > 1 else parts[0]
            else:
                y = self.paged(i, q, k, v)
            x = x + a.o_proj(y)
            x = x + block.mlp(block.post_attention_layernorm(x))
        if self.project == "none":
            return
        if self.project == "last":
            x = x.index_select(0, self.take)
        return net.lm_head(model.norm(x))


def fill(net, group, length, chunk):
    """Prepare causal histories outside timing, skipping the vocabulary projection."""
    for start in range(0, length, chunk):
        Forward([(group, start, min(length, start + chunk))], "none")(net)
