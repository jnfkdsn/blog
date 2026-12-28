"""Is a kernel change also a new compiled graph? PyTorch 2.9 CUDA."""
from collections import Counter
import torch
from torch.nn.attention import sdpa_kernel, SDPBackend
from torch.nn.functional import scaled_dot_product_attention as sdpa
from probe import lower, trace, save


def attention(q,k,v):
    return sdpa(q,k,v,enable_gqa=True)


@torch.no_grad()
def main():
    torch.manual_seed(538)
    parts, events, runs = [], [], Counter()
    def backend(gm, args):
        i = len(parts)+1
        program = lower(gm, args, "sdpa"+str(i), parts)
        def count(*xs):
            runs[i] += 1
            return program(*xs)
        return count
    fn = torch.compile(attention, fullgraph=True, backend=backend, dynamic=None)
    q = torch.randn(8,15,1,64,device="cuda",dtype=torch.bfloat16)
    k,v=torch.randn(2,8,5,2177,64,device="cuda",dtype=q.dtype).unbind()
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        for i,b in enumerate([4,8,4,7]):
            xs = [t[:b].clone() for t in (q,k,v)]
            eager = attention(*xs)
            for x in xs:
                torch._dynamo.mark_dynamic(x,0,min=3,max=12)
            fn(*xs)
            torch.cuda.synchronize()
            y,kernels = trace("sdpa"+str(i),lambda:fn(*xs))
            torch.testing.assert_close(y,eager)
            events.append(dict(b=b,kernels=kernels,counts=dict(runs),
                               error=(y.float()-eager.float()).abs().max().item()))
            print(b,dict(runs), [(e["name"],e["grid"]) for e in kernels])
    save("flash",dict(parts=parts,events=events))


if __name__ == "__main__":
    main()
