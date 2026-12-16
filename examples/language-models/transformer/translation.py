"""Dependency test, not a trained translation model. CPU. Compare against PyTorch layers."""
from math import sqrt
import torch
from torch import nn
from torch.nn import functional as F

# the crane is a bird / machine. Target prefix: start, 那, 只.
SOURCE = ["the", "crane", "is", "a", "bird", "machine", "[MASK]"]
TARGET = ["始", "那", "只", "台", "鹤", "起重机", "止"]
D, H = 8, 2


def compare(name, tensor):
    steps = (tensor[0] - tensor[1]).abs().amax(-1)
    print(name, [round(v, 6) for v in steps.tolist()])
    return steps


def cross(layer, queries, memory):
    # Split nn.MultiheadAttention's packed weight: Q uses target, K and V source.
    ws = layer.in_proj_weight.chunk(3)
    bs = layer.in_proj_bias.chunk(3)
    raw = [F.linear(x, w, b) for x,w,b in zip((queries,memory,memory), ws, bs)]
    q, k, v = [x.reshape(len(x), -1, H, D//H).transpose(1,2) for x in raw]
    p = (q @ k.transpose(-2, -1) / sqrt(D//H)).softmax(-1)
    out = layer.out_proj((p @ v).transpose(1,2).reshape_as(queries))
    expected, weights = layer(queries, memory, memory, average_attn_weights=False)
    torch.testing.assert_close(out, expected)
    torch.testing.assert_close(p, weights)
    return out, raw, p


def decode(layer, x, memory, blocked):
    u = layer.norm1(x)
    a = layer.self_attn(u,u,u,attn_mask=blocked,need_weights=False)[0]
    r = x + a
    c, raw, p = cross(layer.multihead_attn, layer.norm2(r), memory)
    s = r + c
    out = s + layer.linear2(layer.activation(layer.linear1(layer.norm3(s))))
    torch.testing.assert_close(out, layer(x, memory, tgt_mask=blocked))
    return out, (r, raw, p, c)


@torch.no_grad()
def main():
    torch.set_num_threads(1)
    torch.manual_seed(29)
    torch.set_default_dtype(torch.float64)
    se, te, pos = nn.Embedding(len(SOURCE), D), nn.Embedding(len(TARGET), D), nn.Embedding(8,D)
    opts = dict(d_model=D, nhead=H, dim_feedforward=16, dropout=0.,
                batch_first=True, norm_first=True, activation="gelu")
    enc = nn.TransformerEncoderLayer(**opts).eval()
    layers = [nn.TransformerDecoderLayer(**opts).eval() for _ in range(2)]
    head = nn.Linear(D, len(TARGET))
    src = torch.tensor([[0,1,2,3,4],[0,1,2,3,5]])
    t = torch.tensor([[0,1,2],[0,1,2]])
    x = se(src) + pos(torch.arange(5))
    y = te(t) + pos(torch.arange(3))
    print(torch.__version__, "random parameters, CPU float64")
    compare("input", x)
    memory = enc(x)
    assert (compare("bidirectional", memory)>0).all()
    masked = src.clone()
    masked[:,1] = SOURCE.index("[MASK]")
    compare("masked crane", enc(se(masked)+pos(torch.arange(5))))
    # nn.MultiheadAttention uses True for blocked pairs, unlike SDPA.
    future = torch.ones(5,5,dtype=torch.bool).triu(1)
    early = compare("causal", enc(x,src_mask=future))[:-1].max().item()
    print("causal protected rows, max abs", early)
    assert early < 1e-12
    # Directly suppress the changed column AFTER encoding.
    m = memory[:,:-1]
    blocked = future[:3,:3]
    for i, layer in enumerate(layers):
        y, (r, (q,k,v), p, c) = decode(layer, y, memory, blocked)
        print("layer", i+1, "cross shape", list(p.shape))
        compare("after self", r)
        dq = compare("cross Q", q)
        compare("cross K", k)
        compare("cross V", v)
        compare("cross output", c)
        compare("block", y)
        if i == 0:
            assert dq.max() < 1e-12
            print("target 那, head 0", p[0,0,1].tolist())
            truncated, _, _ = cross(layer.multihead_attn, layer.norm2(r), m)
            assert (compare("drop last cross column",truncated)>0).all()
        else:
            assert (dq>0).all()
    compare("logits", head(y))
    # Replace target row 2, keeping source unchanged. Rows 0 and 1 are protected.
    t[1,2] = TARGET.index("台")
    y = te(t) + pos(torch.arange(3))
    for layer in layers:
        y = layer(y, memory[:1].expand_as(memory), tgt_mask=blocked)
    early = compare("target change only",head(y))[:2].max().item()
    print("target protected rows, max abs", early)
    assert early < 1e-12


if __name__ == "__main__":
    main()
