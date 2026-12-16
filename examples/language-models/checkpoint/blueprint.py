"""Config only. Trace the real eager mask helper at the sliding-window boundary."""
import json
from copy import copy

import torch
from transformers import AutoConfig, AutoModelForCausalLM, DynamicCache
from transformers.models.qwen2.modeling_qwen2 import Qwen2Model, repeat_kv

from common import directory


def mask(config, pos):
    n = pos+1
    m = Qwen2Model._prepare_4d_causal_attention_mask_with_cache_position(
        attention_mask=None, sequence_length=1, target_length=n,
        dtype=torch.float32, device=torch.device('cpu'), cache_position=torch.tensor([pos]),
        batch_size=1, config=config, past_key_values=DynamicCache())
    allowed = torch.where(m[0,0,0] == 0)[0]
    return int(allowed[0]), int(allowed[-1]), len(allowed)


def main():
    path = directory(config_only=True)
    raw = json.loads((path/'config.json').read_text())
    c = AutoConfig.from_pretrained(path, local_files_only=True)
    with torch.device('meta'):
        model = AutoModelForCausalLM.from_config(c, attn_implementation='eager')
    print(raw['model_type'], raw['architectures'], type(c).__name__, type(model).__name__)
    print('tied in model', model.lm_head.weight is model.model.embed_tokens.weight)
    for name, p in model.named_parameters():
        if name.startswith('model.layers.') and not name.startswith('model.layers.0.'):
            continue
        print(name, list(p.shape), p.numel())
    d, h, g, f = c.hidden_size, c.num_attention_heads, c.num_key_value_heads, c.intermediate_size
    w, layers = d//h, c.num_hidden_layers
    q, kv = h*w, g*w
    attn = d*(q+kv+kv+q) + q + kv + kv
    mlp = 3*d*f
    block = attn + mlp + 2*d
    parameters = layers*block + c.vocab_size*d + d
    assert parameters == sum(p.numel() for p in model.parameters())
    print('attn, mlp, block', attn, mlp, block)
    print('embedding, other, total', d*c.vocab_size, layers*block+d, parameters)
    # Fields with no trainable entries. Create only the rotary buffers on CPU.
    from transformers.models.qwen2.modeling_qwen2 import Qwen2RotaryEmbedding
    freq = Qwen2RotaryEmbedding(c).inv_freq
    assert freq.numel()*2 == w == 64 and c.rope_theta == 1_000_000
    torch.testing.assert_close(freq, c.rope_theta ** (-torch.arange(0,w,2).float()/w))
    first = model.model.layers[0]
    assert first.input_layernorm.variance_epsilon == c.rms_norm_eps
    print('activation, eps', c.hidden_act, c.rms_norm_eps)
    print('theta, rotated width, frequencies 0 and 8', c.rope_theta, 2*freq.numel(),
          freq[0].item(), freq[8].item())
    for eps in (c.rms_norm_eps, 1e-5):
        print('unit gain, constant 0.001, eps', eps, 'output', .001/(.001**2+eps)**.5)
    print('window switch, window, max_window_layers, max positions',
          c.use_sliding_window, c.sliding_window, c.max_window_layers, c.max_position_embeddings)
    for n in (32767, 32768):
        print('mask position', n, 'first, last, count', mask(c,n))
    no_window = copy(c)
    no_window.sliding_window = None
    print('no window control, mask position 32768', mask(no_window,32768))
    assert mask(c,32767) == (0,32767,32768) and mask(c,32768) == (1,32768,32768)
    assert mask(no_window,32768) == (0,32768,32769)
    per_token = 2*layers*g*w*2
    print('BF16 bytes per position, at 4096, at 32768', per_token, per_token*4096, per_token*32768)
    for p,s in [(0,4),(4,2),(4095,1)]:
        pairs = s*p+s*(s+1)//2
        print('past, new', p, s, 'legal dots per layer', h*pairs, 'dense', h*s*(p+s),
              'useful MACs for QK and AV per layer', 2*w*h*pairs)
    key = torch.empty(1,g,4096,w,dtype=torch.bfloat16)
    repeated = repeat_kv(key, h//g)
    print('single layer K and repeated K, storage bytes',key.untyped_storage().nbytes(),
          repeated.untyped_storage().nbytes(),'alias',key.data_ptr()==repeated.data_ptr())


if __name__ == '__main__':
    main()
