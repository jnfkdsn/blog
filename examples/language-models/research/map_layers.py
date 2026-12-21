"""Translate the case into tensor shapes. Standard library only. Optional file header audit."""
from argparse import ArgumentParser
import hashlib
import json
from math import prod
from pathlib import Path
from collections import Counter

SPEC = json.loads(Path(__file__).with_name('case.json').read_text())
DIGEST = '2f73f917a34fcf7c45554e83a8efb28bb016bdf38a48d2506d928411d4962f1a'


def plan(c):
    latest = {}
    start = c['num_hidden_layers'] - c['num_kv_shared_layers']
    for i, kind in enumerate(c['layer_types']):
        local = kind == 'sliding_attention'
        h = c['head_dim'] if local else c['global_head_dim']
        if i < start:
            latest[kind] = i
        f = c['intermediate_size'] * (2 if i >= start and c['use_double_wide_mlp'] else 1)
        yield i, 'S' if local else 'F', h, latest[kind], f


def shapes(c, serialized=False):
    # For this batch of weights only. Text parameters, tied output counted once.
    d, a, b = c['hidden_size'], c['num_attention_heads'], c['num_key_value_heads']
    p, l = c['hidden_size_per_layer_input'], c['num_hidden_layers']
    assert c['tie_word_embeddings'] and not c['attention_bias'] and not c['attention_k_eq_v']
    out = {'embed_tokens.weight': (c['vocab_size'],d),
           'embed_tokens_per_layer.weight': (c['vocab_size_per_layer_input'],l*p),
           'per_layer_model_projection.weight': (l*p,d),
           'per_layer_projection_norm.weight': (p,), 'norm.weight': (d,)}
    for i, kind, h, source, f in plan(c):
        layer = {'self_attn.q_proj': (a*h,d), 'self_attn.o_proj': (d,a*h),
                 'self_attn.q_norm': (h,), 'per_layer_input_gate': (p,d),
                 'per_layer_projection': (d,p), 'mlp.gate_proj': (f,d),
                 'mlp.up_proj': (f,d), 'mlp.down_proj': (d,f)}
        if source == i or serialized:
            layer.update({'self_attn.k_proj': (b*h,d), 'self_attn.v_proj': (b*h,d),
                          'self_attn.k_norm': (h,)})
        for name in ('input_layernorm','post_attention_layernorm','pre_feedforward_layernorm',
                     'post_feedforward_layernorm','post_per_layer_input_norm'):
            layer[name] = (d,)
        out.update({f'layers.{i}.{key}.weight': shape for key,shape in layer.items()})
        if serialized:
            out[f'layers.{i}.layer_scalar'] = (1,)
    return out


def kv(c, t):
    return sum(2 * 2 * c['num_key_value_heads'] * h *
               (min(t, c['sliding_window'] - 1) if kind == 'S' else t)
               for i,kind,h,src,_ in plan(c) if i == src)


def audit(path):
    raw = path.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == DIGEST
    assert int.from_bytes(raw[:8], 'little') == len(raw)-8
    header = json.loads(raw[8:])
    prefix = 'model.language_model.'
    found = {k[len(prefix):]:tuple(v['shape']) for k,v in header.items() if k.startswith(prefix)}
    assert found == shapes(SPEC, serialized=True)
    assert all(v['dtype']=='BF16' for k,v in header.items() if k.startswith(prefix))
    print('header: all',len(found),'text tensors checked, elements',sum(map(prod,found.values())))
    print('outside the parameter list', Counter(k.split('.')[-2] if k.endswith('.weight') else 'buffer'
          for k in sorted(found.keys()-shapes(SPEC).keys())))


if __name__=='__main__':
    ap = ArgumentParser()
    ap.add_argument('--header', type=Path)
    args = ap.parse_args()
    for count in [20,19]:
        c = dict(SPEC, num_kv_shared_layers=count)
        print('shared',count,'parameters',sum(map(prod,shapes(c).values())))
        print('owners',*[src for i,kind,h,src,f in plan(c)])
        for t in (511,512,513,8192):
            print(t,kv(c,t),'logical retained bytes, BF16')
    print('serialized text elements',sum(map(prod,shapes(SPEC,True).values())))
    if args.header:
        audit(args.header)
