"""Qwen3, common projections and RoPE, two interchangeable reads of the same page pool.

The owner serializes updates on one CUDA stream. Each draft is made current only
after the caller has synchronized. This example never publishes partial layers.
"""

from types import SimpleNamespace

import flashinfer
import torch
from torch.nn import functional as F
from torch.nn.attention.bias import causal_lower_right

from .pages import Pool, descriptor
from .qwen3 import Forward


class Store:
    def __init__(self, net, order, width=16):
        c = net.config
        self.pool = Pool(len(order), width, order)
        self.kv = net.model.embed_tokens.weight.new_full(
            (
                c.num_hidden_layers,
                len(order),
                2,
                width,
                c.num_key_value_heads,
                c.head_dim,
            ),
            float("nan"),
        )
        self.width = width
        self.copies = []

    def copy(self, src, dst, valid):
        self.kv[:, dst, :, :valid].copy_(self.kv[:, src, :, :valid])
        self.copies.append((src, dst, valid))


def positions(tables, starts, width):
    slots = [
        t.locate(i, width)
        for t, start in zip(tables, starts, strict=True)
        for i in range(start, t.length)
    ]
    return tuple(torch.tensor(x, device="cuda", dtype=torch.long) for x in zip(*slots))


class Batch:
    """Precompute writes and either a gather map or a direct FlashInfer plan.

    Each group contains equal-length inputs, as in the contiguous control.
    Flatten groups in original order. A later plan may reuse the workspace only
    after the current batch has finished.
    """

    def __init__(self, store, segments, tables, workspace, *, direct):
        self.store = store
        self.spans = [(len(g.ids), start, end) for g, start, end in segments]
        starts = [h for b, h, end in self.spans for _ in range(b)]
        new = [end - h for b, h, end in self.spans for _ in range(b)]
        if [t.length for t in tables] != [h + q for h, q in zip(starts, new)]:
            raise ValueError("input spans and tables disagree")
        self.where = positions(tables, starts, store.width)
        self.descriptor = descriptor(tables, new, store.width)
        self.direct = direct
        self.inspect = False
        self.first = None
        if direct:
            self.args = [
                torch.tensor(x, device="cuda", dtype=torch.int32)
                for x in self.descriptor
            ]
            self.op = flashinfer.BatchPrefillWithPagedKVCacheWrapper(
                workspace, "NHD", backend="fa2"
            )
            self.plan()
        else:
            self.indices = positions(tables, [0] * len(tables), store.width)

    def plan(self):
        self.op.plan(
            *self.args,
            16,
            8,
            128,
            self.store.width,
            causal=True,
            pos_encoding_mode="NONE",
            q_data_type=torch.bfloat16,
            kv_data_type=torch.bfloat16,
        )

    def write(self, layer, key, value):
        page, slot = self.where
        layer[page, 0, slot] = key
        layer[page, 1, slot] = value

    def read(self, layer, query):
        if self.direct:
            return self.op.run(query, layer)
        # Collect every valid position, then restore the original group shapes.
        page, slot = self.indices
        data = layer[page, :, slot]
        parts = []
        iq = ik = 0
        for b, start, end in self.spans:
            q = end - start
            k, v = data[ik : ik + b * end].view(b, end, 2, 8, 128).unbind(2)
            x = query[iq : iq + b * q].view(b, q, 16, 128)
            mask = causal_lower_right(q, end) if start and q > 1 else None
            z = F.scaled_dot_product_attention(
                x.transpose(1, 2),
                k.transpose(1, 2),
                v.transpose(1, 2),
                is_causal=(not start and q > 1),
                attn_mask=mask,
                enable_gqa=True,
            )
            parts.append(z.transpose(1, 2).reshape(-1, 16, 128))
            iq += b * q
            ik += b * end
        return torch.cat(parts) if len(parts) > 1 else parts[0]

    def __call__(self, i, query, key, value):
        layer = self.store.kv[i]
        self.write(layer, key, value)
        y = self.read(layer, query)
        if i == 0 and self.inspect:
            self.first = (query, key, value, y)
        return y.reshape(len(y), -1)


def append(
    net,
    store,
    workspace,
    names,
    sequences,
    *,
    direct=True,
    projection="last",
    audit=None,
):
    """Each input is the full known sequence. Only its unprocessed suffix is sent."""
    drafts, segments = {}, []
    pool = store.pool
    if not names or len(set(names)) != len(names):
        raise ValueError("need distinct owners")
    try:
        for name, ids in zip(names, sequences, strict=True):
            start = pool.current(name).length
            t = pool.reserve(name, len(ids) - start, store.copy)
            drafts[name] = t
            g = SimpleNamespace(ids=torch.tensor([ids], device="cuda"))
            segments.append((g, start, len(ids)))
        batch = Batch(store, segments, list(drafts.values()), workspace, direct=direct)
        forward = Forward(segments, projection, paged=batch)
        logits = forward(net)
        if audit is not None:
            # Read back the actual input and indices, never on the timing path.
            audit.update(
                ids=forward.ids.tolist(),
                positions=forward.pos[0].tolist(),
                writes=[x.tolist() for x in batch.where],
                layout=[x.tolist() for x in batch.args]
                if direct
                else list(batch.descriptor),
            )
        torch.cuda.synchronize()
    except Exception:
        torch.cuda.synchronize()
        for name, t in drafts.items():
            pool.finish(name, t, abort=True)
        raise
    for name, t in drafts.items():
        pool.finish(name, t)
    return logits
