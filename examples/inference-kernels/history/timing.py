"""GPU measurements for history operators. Graphs use independent private pools."""
import random
import statistics as stats

import torch


def device(min_free_mib):
    free = torch.cuda.mem_get_info()[0] // 2**20
    if free < min_free_mib:
        raise RuntimeError(f"free {free} MiB, reserve {min_free_mib} MiB before starting")
    return dict(gpu=torch.cuda.get_device_name(), torch=torch.__version__,
                cuda=torch.version.cuda, free_MiB=free)


def measure(cases, repeat=12, rounds=15):
    graphs, live = {}, {}
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for name, f in cases.items():
            for _ in range(4):
                f()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                live[name] = f()
            graphs[name] = graph
            for _ in range(3):
                graph.replay()
        stream.synchronize()
        begin, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        begin.record()
        end.record()
        end.synchronize()
        samples = {key: [] for key in graphs}
        order = list(graphs)
        rng = random.Random(713)
        for _ in range(rounds):
            rng.shuffle(order)
            for key in order:
                begin.record()
                for _ in range(repeat):
                    graphs[key].replay()
                end.record()
                end.synchronize()
                samples[key].append(round(begin.elapsed_time(end)*1000/repeat, 4))
    for key, f in cases.items():
        graphs[key].replay()
        actual = live[key]
        saved = tuple(x.clone() for x in actual) if isinstance(actual, tuple) else actual.clone()
        torch.testing.assert_close(saved, f(), atol=2e-5, rtol=2e-4)
    return {k: dict(us=stats.median(t), samples=t) for k, t in samples.items()}
