"""One process, interleaved CUDA graphs. Each sample is microseconds per call."""
import random
import statistics
import torch
import triton


def device(seed, need):
    torch.manual_seed(seed)
    free = torch.cuda.mem_get_info()[0] >> 20
    if free < need:
        raise RuntimeError(f'Allow {need} MiB free for this run (currently {free} MiB)')
    return dict(torch=torch.__version__, cuda=torch.version.cuda, triton=triton.__version__,
                gpu=torch.cuda.get_device_name(), sm=list(torch.cuda.get_device_capability()),
                seed=seed, free_MiB=free)


def rel(x, ref):
    return ((x.float()-ref.float()).norm()/ref.float().norm()).item()


def kernels(fn):
    from torch.profiler import profile, ProfilerActivity
    fn()
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as p:
        fn()
        torch.cuda.synchronize()
    return [e.name for e in p.events() if e.device_type == torch.autograd.DeviceType.CUDA]


def measure(cases, reps=8, rounds=15):
    # One graph per path. Allocate outputs inside the graph, retain them across replays.
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    graphs, keep, times, orders = {}, {}, {k: [] for k in cases}, []
    rng = random.Random(3539)
    with torch.cuda.stream(stream):
        for name, fn in cases.items():
            for _ in range(4):
                fn()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, stream=stream):
                keep[name] = fn()
            graphs[name] = g
            for _ in range(3):
                g.replay()
        events = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
        for e in events:
            e.record()
        stream.synchronize()
        for _ in range(rounds):
            keys = list(cases)
            rng.shuffle(keys)
            orders.append(keys)
            for key in keys:
                start, end = events
                start.record()
                for _ in range(reps):
                    graphs[key].replay()
                end.record()
                end.synchronize()
                times[key].append(start.elapsed_time(end)*1000/reps)
        for key, out in keep.items():
            torch.testing.assert_close(out, cases[key](), rtol=0, atol=0)
    torch.cuda.current_stream().wait_stream(stream)
    return dict(reps=reps, order=orders, samples=times,
                us={k: statistics.median(v) for k,v in times.items()})
