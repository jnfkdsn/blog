"""Small decoder and SwiGLU reference. Random weights; no model download.

Learned absolute position embeddings keep this executable model compact.
The MoE chapters reuse only the row-wise SwiGLU computation.
"""
from pathlib import Path
import argparse
import json
import math

import torch
from torch import nn
from torch.nn import functional as F


def rms_norm(x, weight, eps=1e-6):
    return x * torch.rsqrt(x.square().mean(dim=-1, keepdim=True) + eps) * weight


def swiglu(x, gate, up, down):
    """Weights use mathematical orientations [D,F], [D,F], [F,D]."""
    return (F.silu(x @ gate) * (x @ up)) @ down


class DecoderLayer(nn.Module):
    def __init__(self, d=16, heads=4, f=24):
        super().__init__()
        assert d % heads == 0
        self.heads = heads
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.proj = nn.Linear(d, d, bias=False)
        self.gate = nn.Linear(d, f, bias=False)
        self.up = nn.Linear(d, f, bias=False)
        self.down = nn.Linear(f, d, bias=False)
        self.norm1 = nn.Parameter(torch.ones(d))
        self.norm2 = nn.Parameter(torch.ones(d))

    def forward(self, x, past=None):
        b, s, d = x.shape
        z = rms_norm(x, self.norm1)
        q, k, v = self.qkv(z).chunk(3, dim=-1)
        q, k, v = [a.reshape(b, s, self.heads, d // self.heads)
                   .transpose(1, 2) for a in (q, k, v)]
        past_len = 0 if past is None else past[0].shape[2]
        if past is not None:
            k = torch.cat((past[0], k), dim=2)
            v = torch.cat((past[1], v), dim=2)
        query_pos = past_len + torch.arange(s, device=x.device)
        key_pos = torch.arange(k.shape[2], device=x.device)
        allowed = key_pos[None, :] <= query_pos[:, None]
        scores = (q @ k.transpose(-1, -2)) / math.sqrt(d // self.heads)
        p = scores.masked_fill(~allowed, -torch.inf).softmax(dim=-1)
        a = (p @ v).transpose(1, 2).reshape(b, s, d)
        x = x + self.proj(a)
        z = rms_norm(x, self.norm2)
        x = x + self.down(F.silu(self.gate(z)) * self.up(z))
        return x, (k, v)


class MiniDecoder(nn.Module):
    def __init__(self, vocab=32, d=16, heads=4, f=24, layers=2):
        super().__init__()
        self.embedding = nn.Embedding(vocab, d)
        self.position = nn.Embedding(64, d)
        self.layers = nn.ModuleList([DecoderLayer(d, heads, f) for _ in range(layers)])
        self.norm = nn.Parameter(torch.ones(d))
        self.head = nn.Linear(d, vocab, bias=False)

    def forward(self, token_ids, cache=None):
        offset = 0 if cache is None else cache[0][0].shape[2]
        positions = offset + torch.arange(token_ids.shape[1], device=token_ids.device)
        x = self.embedding(token_ids) + self.position(positions)
        new_cache = []
        for i, layer in enumerate(self.layers):
            x, kv = layer(x, None if cache is None else cache[i])
            new_cache.append(kv)
        return self.head(rms_norm(x, self.norm)), new_cache


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, default=Path(__file__).resolve().parents[1] / 'runs/irregular/model.json')
    args = parser.parse_args()
    torch.manual_seed(17)
    torch.set_num_threads(1)
    model = MiniDecoder().double().eval()
    ids = torch.tensor([[2, 5, 7, 3, 1], [4, 2, 9, 6, 8]])
    with torch.no_grad():
        full, cache_full = model(ids)
        cache, pieces = None, []
        for i in range(ids.shape[1]):
            y, cache = model(ids[:, i:i+1], cache)
            pieces.append(y)
        incremental = torch.cat(pieces, dim=1)
        torch.testing.assert_close(full, incremental, atol=1e-12, rtol=1e-12)
        altered = ids.clone()
        altered[:, -1] = 12
        changed, _ = model(altered)
        torch.testing.assert_close(changed[:, :-1], full[:, :-1], atol=0, rtol=0)
        x = torch.randn(2, 5, 16, dtype=torch.float64)
        g, u, w = [torch.randn(*s, dtype=torch.float64) for s in ((16,24),(16,24),(24,16))]
        rows = torch.stack([swiglu(row, g, u, w) for row in x.reshape(-1,16)])
        torch.testing.assert_close(rows.reshape_as(x), swiglu(x,g,u,w))
    report = dict(torch=torch.__version__, device='cpu', dtype='float64',
                  token_shape=list(ids.shape), hidden_shape=[2,5,16], logits_shape=list(full.shape),
                  cache_shape_per_layer=list(cache_full[0][0].shape), layers=2,
                  cached_decode_max_error=(full-incremental).abs().max().item(),
                  future_token_changed_prefix_max_error=(changed[:,:-1]-full[:,:-1]).abs().max().item(),
                  ffn_parameters=3*16*24, ffn_matmul_flops=6*10*16*24,
                  checks=['cached decode equals full causal prefill', 'future token leaves prefix unchanged',
                          'SwiGLU batched equals independent rows'])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
