"""Single, unpadded sequence. A small Qwen2.5 reader: no Transformers model code."""
import json

import torch
from safetensors.torch import load_file
from torch.nn import functional as F


def rotate(x, phase, adjacent=False):
    if adjacent:  # deliberately wrong for these checkpoint rows
        pairs = x.unflatten(-1, (-1,2))
        a, b = pairs.unbind(-1)
    else:
        a, b = x.chunk(2, dim=-1)
    u = a*phase.cos() - b*phase.sin()
    v = b*phase.cos() + a*phase.sin()
    if adjacent:
        return torch.stack((u,v), -1).flatten(-2)
    return torch.cat((u,v), -1)


def read(q, k, v, p, wrong_group=False):
    # Merge the adjacent query heads of one group into its sequence of queries.
    # The mask remains per query row. No explicit repeat of the cached history.
    h, s, d = q.shape
    g, t, _ = k.shape
    r = h//g
    allowed = torch.arange(t) <= (p+torch.arange(s))[:, None]
    if wrong_group:
        q = q.reshape(r,g,s,d).transpose(0,1).reshape(h,s,d)
    scores = q.reshape(g, r*s, d) @ k.transpose(-1,-2) * d**-0.5
    attn = scores.view(g,r,s,t).masked_fill(~allowed, -torch.inf).softmax(-1)
    out = (attn.view(g,r*s,t) @ v).view(g,r,s,d)
    if wrong_group:
        out = out.transpose(0,1)
    return out.reshape(h,s,d).transpose(0,1).reshape(s,h*d)


class Reader:
    def __init__(self, path):
        self.w = load_file(str(path/'model.safetensors'), device='cpu')
        self.c = json.loads((path/'config.json').read_text())
        self.table = self.w['model.embed_tokens.weight'].float()
        assert self.c['tie_word_embeddings'] and 'lm_head.weight' not in self.w

    def norm(self, x, key):
        inv = torch.rsqrt(x.square().mean(-1, keepdim=True) + self.c['rms_norm_eps'])
        return x * inv * self.w[key].float()

    @torch.no_grad()
    def forward(self, ids, past=None, *, fault=None, trace=None):
        # The supported checkpoint uses a fixed frequency table and equal head widths.
        c, w = self.c, self.w
        h, g = c['num_attention_heads'], c['num_key_value_heads']
        d, s = c['hidden_size']//h, len(ids)
        p = 0 if past is None else past[0][0].size(1)
        if not (0 < s and p+s <= c['max_position_embeddings']):
            raise ValueError('use a nonempty input within the declared context')
        pos = torch.arange(p,p+s).float()
        freq = 1.0 / (c['rope_theta'] ** (torch.arange(0,d,2).float()/d))
        phase = pos[:, None] * freq
        x = self.table[ids]
        if trace is not None:
            trace['embed'] = x
        new = []
        for i in range(c['num_hidden_layers']):
            prefix = f'model.layers.{i}.'
            u = self.norm(x, prefix+'input_layernorm.weight')
            a = prefix+'self_attn.'

            def project(name, n):
                weight = w[a+name+'_proj.weight'].float()
                bias = w[a+name+'_proj.bias'].float()
                if fault == 'transpose' and i == 0 and name == 'q':
                    weight = weight.T
                if fault == 'bias' and i == 0 and name == 'k':
                    bias = None
                return F.linear(u, weight, bias).view(s,n,d).transpose(0,1)

            q, k, v = project('q',h), project('k',g), project('v',g)
            if trace is not None:
                trace[i,'q0'],trace[i,'k0'],trace[i,'v'] = q,k,v
            q, k = [rotate(z,phase,fault == 'adjacent' and i == 0) for z in (q,k)]
            if trace is not None:
                trace[i,'q'],trace[i,'k'] = q,k
            if past is not None:
                k = torch.cat((past[i][0], k), 1)
                v = torch.cat((past[i][1], v), 1)
            new.append((k, v))
            context = read(q,k,v,p, fault == 'groups' and i == 0)
            if trace is not None:
                trace[i,'context'] = context
            x = x + F.linear(context, w[a+'o_proj.weight'].float())
            u = self.norm(x,prefix+'post_attention_layernorm.weight')
            mlp = prefix+'mlp.'
            gate = F.linear(u,w[mlp+'gate_proj.weight'].float())
            up = F.linear(u,w[mlp+'up_proj.weight'].float())
            x = x + F.linear(F.silu(gate)*up,w[mlp+'down_proj.weight'].float())
            if trace is not None:
                trace[i,'block'] = x
        x = self.norm(x,'model.norm.weight')
        if trace is not None:
            trace['norm'] = x
        return F.linear(x, self.table), new
