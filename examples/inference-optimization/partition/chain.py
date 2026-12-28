"""Measure all ten segment costs and all eight assemblies on a four-op chain."""
from itertools import combinations
import random
from statistics import median

import torch

from cuts import residual
from probe import save


def segment(i, j):
    # Each callable contains operations (i,j]. Outside data (skip, gain) are fixed.
    def run(a, skip, gain):
        if i == 0:
            a = a.float() + skip.float()
        if i < 2 <= j:
            a = a * torch.rsqrt(a.square().mean(-1,True) + 1e-6)
        if i < 3 <= j:
            a = a * gain
        if j == 4:
            a = a.bfloat16()
        return a
    return run


def time_us(g, loops=200):
    start, stop = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(loops):
        g.replay()
    stop.record()
    stop.synchronize()
    return 1000 * start.elapsed_time(stop) / loops


@torch.no_grad()
def main():
    torch.manual_seed(363)
    rng = random.Random(505)
    torch.cuda.set_stream(torch.cuda.Stream())
    x, skip = [torch.randn(32,2048,device="cuda",dtype=torch.bfloat16) for _ in range(2)]
    gain = torch.randn(2048, device="cuda")
    states = [x]
    for i in range(4):
        states.append(segment(i,i+1)(states[-1],skip,gain))
    assert torch.equal(residual(x,skip,gain),states[-1])
    intervals = list(combinations(range(5),2))
    plans = [(0,*sub,4) for n in range(4) for sub in combinations([1,2,3],n)]
    units = {}
    for i,j in intervals:
        fn = torch.compile(segment(i,j), fullgraph=True, dynamic=False)
        for _ in range(4):
            fn(states[i],skip,gain)
        units[i,j] = fn

    single, packed = {}, {}
    for copies,times in ((1,single),(16,packed)):
        collect(states,units,skip,gain,intervals,plans,copies,times,rng)
    save("chain", dict(batch=32, width=2048, replay_us=single, packed_us=packed))


def collect(states, units, skip, gain, intervals, plans, copies, times, rng):
    graphs, keep = {}, []
    for path in intervals + plans:
        key = "".join(map(str,path))
        if key in graphs:  # same 04
            continue
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=torch.cuda.current_stream()):
            for _ in range(copies):
                y = states[path[0]]
                for i,j in zip(path,path[1:]):
                    y = units[i,j](y,skip,gain)
        y.fill_(torch.nan)
        g.replay()
        torch.testing.assert_close(y,states[path[-1]],rtol=.02,atol=.001)
        graphs[key] = g
        keep.append(y)
        times[key] = []
        time_us(g,100)
    for _ in range(24):
        order = list(graphs)
        rng.shuffle(order)
        for key in order:
            times[key].append(time_us(graphs[key],200 if copies==1 else 25)/copies)
    print({k:round(median(v),3) for k,v in times.items()})


if __name__ == "__main__":
    # All ten static closures share one Python code object (default limit 8).
    with torch._dynamo.config.patch(recompile_limit=16):
        main()
