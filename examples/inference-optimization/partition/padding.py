"""One read-only attention, seven real prefixes. Compare capacities, not end-to-end TPS."""
import hashlib
import os
from pathlib import Path
from statistics import median


import torch
import transformers
from transformers.models.llama.modeling_llama import apply_rotary_pos_emb
from torch.nn.attention import sdpa_kernel, SDPBackend
from torch.nn.functional import scaled_dot_product_attention as sdpa

from probe import trace, save
REV = "f8027fd0eaeea54caa13c31d31b9fdc459c38b49"
SHA = "7aaff6661428bed033abba9522bec81938678642cca3181fe752b6ca9e1e540f"
FIRST_ROW = int(os.environ.get("FIRST_ROW", "0"))

TRAIN = [129, 513, 2049, 3073]
TEST = [257, 1025, 2177, 3585]


def layer_zero(net, length):
    # Seven independent synthetic token sequences. One QKV projection per operand.
    b = torch.arange(FIRST_ROW, FIRST_ROW+7, device="cuda")[:,None]
    t = torch.arange(length, device="cuda")[None,:]
    ids = 1 + (1009*b + 131*t + 17*t*t) % 49151
    model = net.model
    x = model.embed_tokens(ids)
    pos = torch.arange(length,device=x.device)[None, :]
    cos, sin = model.rotary_emb(x,pos)
    block = model.layers[0]
    z = block.input_layernorm(x)
    attn = block.self_attn

    def heads(linear):
        return linear(z).view(7,length,-1,64).transpose(1,2)

    q,k = apply_rotary_pos_emb(heads(attn.q_proj), heads(attn.k_proj), cos,sin)
    return q.contiguous(), k.contiguous(), heads(attn.v_proj).contiguous()


def measure(fn, loops):
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(loops):
        fn()
    end.record()
    end.synchronize()
    return 1000 * start.elapsed_time(end) / loops


def pairs(methods):
    for f in methods.values():
        measure(f, 150)
    samples = []
    for i in range(32):
        order = [7,8] if i%2==0 else [8,7]
        times = {b:measure(methods[b],100) for b in order}
        samples.append([times[7], times[8]])
    return samples


def diff(a,b):
    return dict(changed=int((a!=b).sum()),max_abs=(a.float()-b.float()).abs().max().item())


def case(source, length):
    q,k,v = source
    originals = [q[:,:,length-1:length], k[:,:,:length], v[:,:,:length]]
    # Identical aligned base and strides in both widths. Row 7 is private scratch.
    padded = [torch.cat((a,torch.zeros_like(a[:1])),0).contiguous() for a in originals]
    u,m,n = [a.float() for a in originals]
    ref = ((u @ m.repeat_interleave(3,1).transpose(-1,-2) / 8).softmax(-1)
           @ n.repeat_interleave(3,1))
    calls, graphs, outputs, kernels, errors = {}, {}, {}, {}, {}
    for b in [7,8]:
        args = tuple(a[:b] for a in padded)
        def fn(xs=args):
            return sdpa(*xs,enable_gqa=True)
        calls[b] = fn
        for _ in range(4):
            fn()
        actual, kernels[b] = trace(f"read{length}b{b}",fn)
        errors[b] = diff(actual[:7],ref)
        torch.testing.assert_close(actual[:7].float(),ref,atol=.005,rtol=.01)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=torch.cuda.current_stream()):
            out = fn()
        out.fill_(torch.nan)
        g.replay()
        assert torch.equal(out,actual)
        graphs[b], outputs[b] = g,out
    first = outputs[8][:7].clone()
    for a in padded:
        a[7].fill_(1.)
    graphs[8].replay()
    assert torch.equal(first,outputs[8][:7]) and (outputs[8][7]==1).all()
    for a in padded:
        a[7].zero_()
    raw = dict(eager=pairs(calls), replay=pairs({b:g.replay for b,g in graphs.items()}))

    # Separate matched window: update seven live K/V slots inside each timed call.
    # Neither arm clears or writes row 7. Repeating a call overwrites the same slots.
    live = [a[:,:,length-1:length].contiguous() for a in (k,v)]
    def append(b):
        for buf, row in zip(padded[1:], live):
            buf[:7,:,-1:].copy_(row)
        return calls[b]()

    for b in [7,8]:
        for a in padded[1:]:
            a[:7,:,-1:].fill_(torch.nan)
        actual = append(b)
        assert torch.equal(actual[:7],outputs[b][:7])
        assert all(torch.equal(a[:7],r) and not a[7].count_nonzero()
                   for a,r in zip(padded, originals))
    raw["append"] = pairs({b:lambda size=b:append(size) for b in [7,8]})
    # Test an independent successor over all seven saved histories.
    continued = [torch.cat((a[:7],next_row[:,:,length:length+1]),2)
                 for a,next_row in zip(padded[1:],(k,v))]
    query = q[:,:,length:length+1].contiguous()
    next_y = sdpa(query,*continued,enable_gqa=True)
    control = sdpa(query,k[:,:,:length+1].contiguous(),v[:,:,:length+1].contiguous(),enable_gqa=True)
    assert torch.equal(next_y,control)
    print(length,[(name,round(median(b-a for a,b in rows),3)) for name,rows in raw.items()])
    return dict(length=length,kernels=kernels,errors=errors,between=diff(first,outputs[7]),
                independent_scratch=True, next_equal=True, timings_us=raw)


@torch.inference_mode()
def main():
    torch.cuda.set_stream(torch.cuda.Stream())
    torch.backends.cuda.matmul.allow_tf32 = False
    folder = Path(os.environ["SMOL"])
    with (folder/"model.safetensors").open("rb") as f:
        assert hashlib.file_digest(f,"sha256").hexdigest()==SHA
    net = transformers.LlamaForCausalLM.from_pretrained(
        folder, local_files_only=True, dtype=torch.bfloat16, attn_implementation="sdpa").eval().cuda()
    source = layer_zero(net,max(TEST+TRAIN)+1)
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        samples = [case(source,h) for h in TRAIN+TEST]
    save("padding",dict(model=REV,transformers=transformers.__version__,
                        first_row=FIRST_ROW,train=TRAIN,test=TEST,samples=samples))


if __name__=="__main__":
    main()
