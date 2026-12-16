"""Compare all layers, all new rows, and cache prefixes. Only short CPU FP32 runs."""
from unittest.mock import patch
import json
import torch
from transformers.models.qwen2 import modeling_qwen2 as hf

from common import directory, load, IDS
from reader import Reader

STAGES = ('q0','k0','v','q','k','context','block')


def reference(model, ids, cache=None):
    seen, handles = {}, []
    def save(module, key, block=False):
        def hook(module, args, out):
            if block:
                out = out[0]
            seen[key] = out[0].detach()
        handles.append(module.register_forward_hook(hook))
    save(model.model.embed_tokens, 'embed')
    save(model.model.norm, 'norm')
    for i, layer in enumerate(model.model.layers):
        save(layer,(i,'block'),True)
    rotate = hf.apply_rotary_pos_emb
    attention = hf.eager_attention_forward
    n = 0

    def capture(q,k,*args,**kwargs):
        nonlocal n
        seen[n,'q0'], seen[n,'k0'] = q[0], k[0]
        a,b = rotate(q,k,*args,**kwargs)
        seen[n,'q'], seen[n,'k'] = a[0], b[0]
        n += 1
        return a,b

    def observe(module,q,k,v,*args,**kwargs):
        out, weights = attention(module,q,k,v,*args,**kwargs)
        i = module.layer_idx
        seen[i,'v'] = v[0,:,-len(ids):]
        seen[i,'context'] = out[0].flatten(1)
        return out, weights

    try:
        with patch.object(hf, 'apply_rotary_pos_emb', capture), \
             patch.object(hf, 'eager_attention_forward', observe):
            out = model(torch.tensor([ids]), past_key_values=cache, use_cache=True)
    finally:
        for handle in handles:
            handle.remove()
    assert n == 24
    return out.logits[0], out.past_key_values, seen


def delta(a,b):
    assert a.shape == b.shape
    return (a-b).abs().max().item()


def check(a,b):
    err = delta(a,b)
    torch.testing.assert_close(a, b, atol=1e-3, rtol=1e-5)
    return err


def compare(tag, actual, wanted, past, expected, trace, ref):
    assert set(trace) == set(ref)
    e = check(trace['embed'], ref['embed'])
    final = check(trace['norm'], ref['norm'])
    worst = [max(check(trace[i,n],ref[i,n]) for i in range(24)) for n in STAGES]
    kv = max(check(pair[j], expected[i][j][0]) for i,pair in enumerate(past) for j in range(2))
    diff = check(actual, wanted)
    print(tag, 'embed', e, 'per-stage max', [float(f'{v:.5g}') for v in worst],
          'norm', final, 'all KV', kv, 'logits', diff)


def layout(reader):
    w = reader.w
    print('file tensors, numel, dtype',len(w),sum(p.numel() for p in w.values()),
          sorted(set(str(p.dtype) for p in w.values())))
    assert len(w) == 290 and sum(p.numel() for p in w.values()) == 494032768
    prefix = 'model.layers.0.self_attn.'
    weights = [w[prefix+s+'_proj.weight'].float() for s in 'qkv']
    biases = [w[prefix+s+'_proj.bias'].float() for s in 'qkv']
    x = reader.norm(reader.table[IDS], 'model.layers.0.input_layernorm.weight')
    separate = [torch.nn.functional.linear(x,m,b) for m,b in zip(weights,biases)]
    packed = torch.nn.functional.linear(x,torch.cat(weights),torch.cat(biases))
    print('packed, split by 896+128+128', list(packed.shape), 'errors',
          [check(a,b) for a,b in zip(separate,packed.split([896,128,128],dim=1))])


@torch.no_grad()
def main():
    path = directory()
    file = path / 'model.safetensors'
    with file.open('rb') as f:
        length = int.from_bytes(f.read(8), 'little')
        index = json.loads(f.read(length))
    print('file size and header length',file.stat().st_size,length)
    print('embedding entry',index['model.embed_tokens.weight'])
    assert file.stat().st_size == 8 + length + 2*494032768
    reader = Reader(path)
    layout(reader)
    model = load(path)
    print('tied',model.lm_head.weight is model.model.embed_tokens.weight,
          'parameter count',sum(p.numel() for p in model.parameters()))
    assert model.lm_head.weight is model.model.embed_tokens.weight
    assert set(reader.w) == set(dict(model.named_parameters()))
    for name, param in model.named_parameters():
        assert torch.equal(reader.w[name].float(),param), name
    print('every unique parameter matches FP32 expansion, stages', STAGES)
    truth, expected, full = reference(model,IDS)
    trace = {}
    z, kv = reader.forward(IDS,trace=trace)
    compare('whole',z,truth,kv,expected,trace,full)
    print('layer, max errors in stage order')
    for i in range(24):
        print(i, *[f'{delta(trace[i,n],full[i,n]):.4g}' for n in STAGES])
    print('shape of layer 0 K', list(expected[0][0].shape))
    for sizes in [(4,2),(4,1,1),(1,3,2)]:
        old, theirs, start = None,None,0
        for size in sizes:
            ids = IDS[start:start+size]
            end = start+size
            r, theirs, seen = reference(model, ids, theirs)
            mine = {}
            actual, old = reader.forward(ids,old,trace=mine)
            compare(f'{start}+{size}',actual,r,old,theirs,mine,seen)
            cache_err = max(check(pair[j],expected[i][j][0,:,:end])
                            for i,pair in enumerate(old) for j in range(2))
            print('vs full: cache',cache_err,'HF logits',check(r,truth[start:end]),
                  'reader logits',check(actual,truth[start:end]))
            start = end
        assert start == len(IDS)
    for fault in ('transpose','bias','adjacent','groups'):
        broken = {}
        bad,_ = reader.forward(IDS, fault=fault,trace=broken)
        diffs = {n:delta(trace[0,n],broken[0,n]) for n in STAGES}
        first = next(n for n in STAGES if diffs[n] > 1e-4)
        print('fault',fault,'first',first,'max there',round(diffs[first],5),
              'logits',round(delta(z,bad),5),
              'same top rows',int((z.argmax(-1)==bad.argmax(-1)).sum()))
        if fault == 'bias':
            delta_key = (trace[0,'k'] - broken[0,'k']).repeat_interleave(7,0)
            raw_bias = (trace[0,'k0'] - broken[0,'k0']).repeat_interleave(7,0)
            query = trace[0,'q'][:,-1:, :]
            for name, change in [('same offset',raw_bias),('rotated offset',delta_key)]:
                shift = (query @ change.transpose(-1,-2))/8
                print(name,'max span across columns',float((shift.amax(-1)-shift.amin(-1)).max()))
            print('first row / later rows error in context',
                  delta(trace[0,'context'][0],broken[0,'context'][0]),
                  delta(trace[0,'context'][1:],broken[0,'context'][1:]))
        assert first == dict(transpose='q0',bias='k0',adjacent='q',groups='context')[fault]
    print('one-step margin', (truth[3].topk(2).values[0]-truth[3].topk(2).values[1]).item())


if __name__ == '__main__':
    main()
