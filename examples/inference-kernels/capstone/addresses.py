"""Counterfactual: 28 reads with the same query and identical bytes at 1 or 28 addresses."""
import sys
from delivery import capture,paired
from rounds import Run,get,REV
from fixture import torch,preflight,save


def test(profile):
    r = Run(get()[0])
    tabs = r.reserve(False)
    ops = {k:r.prepare(k,tabs,torch.empty(64<<20,device="cuda",dtype=torch.uint8))
           for k in ("native","trial")}
    op,f = ops["native"]
    op.inspect = True
    f(r.net)
    q = op.first[0]
    # Dedicated scratch copies. The original, independent layers are not overwritten.
    mem = r.store.kv[0].unsqueeze(0).repeat(28,1,1,1,1,1)
    banks = list(mem.unbind())
    def sweep(key,size):
        for j in range(28):
            y = ops[key][0].read(banks[j%size],q)
        return y
    if profile:
        key,n = profile
        for _ in range(5):
            sweep(key,int(n))
        torch.cuda.synchronize()
        torch.cuda.profiler.start()
        sweep(key,int(n))
        torch.cuda.synchronize()
        torch.cuda.profiler.stop()
        return
    graphs = {}
    for k in ops:
        for n in [1,2,4,28]:
            graphs[k,n] = capture(lambda:sweep(k,n))
            assert torch.equal(graphs[k,n][1],graphs[k,1][1])
    samples = {n:paired({k:graphs[k,n][0].replay for k in ops},21,2) for n in [1,2,4,28]}
    save("addresses",rev=REV,pool=banks[0].nbytes,samples=samples)


if __name__=="__main__":
    with torch.inference_mode():
        preflight(5650)
        test(sys.argv[1:])
