"""Packed Qwen2.5-0.5B projections, continuous per-request K/V. CPU FP32."""

from pathlib import Path
import sys

import torch
from torch.nn import functional as F

from .rows import selected

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "language-models" / "checkpoint"))
from reader import Reader, read, rotate


class PackedReader(Reader):
    def hidden(self, plan, past, *, wrong_origin=False):
        rows = plan["rows"]
        ids = [token for _, _, token in rows]
        names = list(dict.fromkeys(name for name, _, _ in rows))
        sizes = [sum(r == name for r, _, _ in rows) for name in names]
        updated = {name: [] for name in names}
        h, g = self.c["num_attention_heads"], self.c["num_key_value_heads"]
        d = self.c["hidden_size"] // h
        # Corrupt only the first chunk of B, never the causal mask or write slots.
        pos = torch.tensor(
            [i if wrong_origin and name == "B" else p for i, (name, p, _) in enumerate(rows)]
        )
        freq = 1.0 / self.c["rope_theta"] ** (torch.arange(0, d, 2).float() / d)
        phase = pos[:, None] * freq
        x = self.table[ids]
        for depth in range(self.c["num_hidden_layers"]):
            root = f"model.layers.{depth}."
            u = self.norm(x, root + "input_layernorm.weight")

            def project(name, heads):
                key = root + "self_attn." + name + "_proj."
                v = F.linear(u, self.w[key + "weight"].float(), self.w[key + "bias"].float())
                return v.view(len(rows), heads, d).transpose(0, 1)

            q = rotate(project("q", h), phase)
            k = rotate(project("k", g), phase)
            v = project("v", g)
            contexts = []
            # Split only the attention operation. read uses j <= old + local_row.
            for name, qi, ki, vi in zip(
                names, q.split(sizes, 1), k.split(sizes, 1), v.split(sizes, 1), strict=True
            ):
                old = 0
                if name in past:
                    pk, pv = past[name][depth]
                    old = pk.size(1)
                    ki, vi = torch.cat((pk, ki), 1), torch.cat((pv, vi), 1)
                else:
                    ki, vi = ki.clone(), vi.clone()
                updated[name].append((ki.contiguous(), vi.contiguous()))
                contexts.append(read(qi, ki, vi, old))
            x = x + F.linear(torch.cat(contexts), self.w[root + "self_attn.o_proj.weight"].float())
            u = self.norm(x, root + "post_attention_layernorm.weight")

            def mlp(name):
                return self.w[root + "mlp." + name + "_proj.weight"].float()

            x = x + F.linear(F.silu(F.linear(u, mlp("gate"))) * F.linear(u, mlp("up")), mlp("down"))
        return self.norm(x, "model.norm.weight"), updated

    def project(self, hidden, plan, mode="selected"):
        # Return original input row -> logit vector. Slicing after the head keeps
        # the arithmetic of the full projection, even if the output is smaller.
        keep = selected(plan)
        if mode == "all":
            return dict(enumerate(F.linear(hidden, self.table)))
        if mode == "slice":
            y = F.linear(hidden, self.table)[keep]
        elif mode == "selected":
            y = F.linear(hidden[keep], self.table)
        else:
            raise ValueError(mode)
        return dict(zip(keep, y, strict=True))
