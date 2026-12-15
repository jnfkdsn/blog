"""Repeated alternating CUDA Graph timing, separate from correctness/profiling."""
import time
import statistics
import torch


def alternating(functions,rounds=6,repeats=100,warm_seconds=.4,iterations_per_replay=16):
    graphs={}
    for name,fn in functions.items():
        for _ in range(3): fn()
        torch.cuda.synchronize()
        graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            for _ in range(iterations_per_replay): fn()
        graphs[name]=graph
    until=time.monotonic()+warm_seconds
    while time.monotonic()<until:
        for graph in graphs.values(): graph.replay()
        torch.cuda.synchronize()
    samples={name:[] for name in graphs}
    for r in range(rounds):
        names=list(graphs)
        if r%2: names.reverse()
        for name in names:
            start,end=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
            start.record()
            for _ in range(repeats): graphs[name].replay()
            end.record(); end.synchronize()
            samples[name].append(start.elapsed_time(end)*1000/(repeats*iterations_per_replay))
    return dict(unit='us',method='CUDA Graph replay; CUDA events; reversed order each round',
                rounds=rounds,repeats=repeats,iterations_per_replay=iterations_per_replay,samples=samples,
                medians={name:statistics.median(s) for name,s in samples.items()})
