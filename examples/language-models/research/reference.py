"""Run the real text classes at full shape on meta, then small random widths on CPU."""
from unittest.mock import patch
import torch
import transformers
from transformers.models.gemma4 import modeling_gemma4 as hf
from map_layers import SPEC, shapes, plan


def build(c):
    cfg = hf.Gemma4TextConfig(**c)
    cfg._attn_implementation = 'eager'
    return hf.Gemma4ForCausalLM(cfg).eval()


def inventory(c):
    with torch.device('meta'):
        model = build(c)
    expected = shapes(c)
    got = {n: tuple(p.shape) for n,p in model.model.named_parameters()}
    assert got == expected
    assert model.lm_head.weight is model.model.embed_tokens.weight
    for i,_,_,source,_ in plan(c):
        module = model.model.layers[i].self_attn
        assert hasattr(module, 'k_proj') == (source == i)
    print('shared', c['num_kv_shared_layers'], 'named tensors',len(got),
          'parameters',sum(p.numel() for p in model.parameters()))


@torch.inference_mode()
def compare(c):
    c = dict(c, vocab_size=64, vocab_size_per_layer_input=64, hidden_size=32,
             hidden_size_per_layer_input=8, intermediate_size=64,
             head_dim=8, global_head_dim=16)
    torch.manual_seed(47)
    model = build(c)
    x = (torch.arange(514)[None] * 11 + 3) % 61 + 3
    full = model(x, use_cache=False).logits
    original = hf.eager_attention_forward
    track = {}
    owners = {i:s for i,_,_,s,_ in plan(c)}

    def observe(module, q, k, v, mask, **kw):
        i = module.layer_idx
        if owners[i] != i:
            # Each consuming layer sees the exact K and V objects of its source.
            src_k, src_v = track[owners[i]]
            assert k is src_k and v is src_v
        track[i] = (k,v)
        if i in (13, 14, 15, 16, 19) and q.size(2) == 2:
            times = []
            for row in mask[0,0]:
                visible = (row == 0).nonzero().flatten()
                times.append((int(visible[0]), int(visible[-1]),len(visible)))
            print('layer',i,'source',owners[i],'key rows',k.size(2),'visible',times)
        return original(module,q,k,v,mask,**kw)

    cache, start = None, 0
    with patch.object(hf, 'eager_attention_forward', observe):
        for end in [511,513,514]:
            track.clear()
            part = model(x[:,start:end], past_key_values=cache, use_cache=True)
            cache = part.past_key_values
            want = full[:,start:end]
            assert len(track) == 35 and len(cache.layers) == 35-c['num_kv_shared_layers']
            assert cache.get_seq_length() == end
            torch.testing.assert_close(part.logits, want, atol=2e-5, rtol=2e-5)
            keys = cache.layers[13].keys
            storage_rows = keys.untyped_storage().nbytes() // (keys.element_size()*keys.size(-1))
            print('to',end,'cache layers',len(cache.layers),'S logical rows',keys.size(-2),
                  'S underlying rows',storage_rows,'F rows',cache.layers[14].keys.size(-2),
                  'max logit diff %.4g' % (part.logits-want).abs().max())
            assert keys.size(-2) == 511 and cache.layers[14].keys.size(-2) == end
            start = end

    def omit_first(module, q, k, v, mask, **kw):
        if module.layer_idx == target and q.size(2) == 2:
            assert mask[0, 0, 0, 0] == 0
            assert bool(mask[0, 0, 1, 0] == 0) == (target == 14)
            mask = mask.clone()
            mask[..., 0, 0] = torch.finfo(mask.dtype).min
        return original(module, q, k, v, mask, **kw)

    def tail():
        state = model(x[:, :511], use_cache=True).past_key_values
        two = model(x[:, 511:513], past_key_values=state, use_cache=True)
        # Snapshot before the next append. The global layers still start at 0.
        saved = [(layer.keys.clone(), layer.values.clone())
                 for layer in two.past_key_values.layers]
        one = model(x[:, 513:], past_key_values=two.past_key_values, use_cache=True)
        return torch.cat((two.logits, one.logits), dim=1), saved

    baseline, before = tail()
    # The layer-14 query in row 512 is global and must keep seeing column 0.
    last_writer = len(before) - 1
    assert last_writer == 34 - c['num_kv_shared_layers']
    tests = (15, 13, 14) if last_writer == 14 else (14,)
    for target in tests:
        with patch.object(hf, 'eager_attention_forward', omit_first):
            wrong, after = tail()
        changed = []
        for i, (old, new) in enumerate(zip(before, after)):
            for name, a, b in zip(('K', 'V'), old, new):
                diff = (a-b).abs().amax(dim=(0, 1, 3))
                start_pos = 513 - diff.numel()
                for row in diff.nonzero().flatten().tolist():
                    changed.append((i, name, row+start_pos))
        # In these tests the fault can reach at most one subsequent writer.
        expected = [] if target >= last_writer else [
            (last_writer, 'K', 511), (last_writer, 'V', 511)]
        assert len(after) == len(before) and changed == expected
        print('changed cache (layer, kind, position) after two rows', changed)
        delta = (wrong-baseline).abs().amax(dim=(0, 2))
        assert delta[0] > 1e-5
        if target >= last_writer:
            assert (delta[1:] == 0).all()
        print('hide column 0 at layer', target, 'only for 511, max diff at 511/512/513',
              *['%.5g' % z for z in delta])


if __name__ == '__main__':
    torch.set_num_threads(1)
    print('torch',torch.__version__,'transformers',transformers.__version__)
    for n in [20,19]:
        case = dict(SPEC,num_kv_shared_layers=n)
        inventory(case)
        compare(case)
