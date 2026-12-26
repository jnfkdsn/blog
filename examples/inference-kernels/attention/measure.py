from pathlib import Path
import json, sys, time, statistics, tempfile
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'projection'))
from common import torch, save, events, single, med, ROOT


def preflight(mib=1024):
    torch.cuda.set_stream(torch.cuda.Stream())
    free = torch.cuda.mem_get_info()[0]
    print('free MiB', free//2**20)
    if free < mib*2**20:
        raise MemoryError(f'require at least {mib} MiB free')
    torch.manual_seed(4567)


def wall(f, n=11):
    out = []
    for _ in range(n):
        torch.cuda.synchronize()
        t = time.perf_counter_ns()
        f()
        torch.cuda.synchronize()
        out.append(round((time.perf_counter_ns()-t)/1000,2))
    return out


def graph(fn, calls=12):
    for _ in range(3):
        fn()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g,stream=torch.cuda.current_stream()):
        for _ in range(calls):
            fn()
    return g


def sample(graphs,calls=12,rounds=11):
    rows=events({k:single(g.replay) for k,g in graphs.items()},repeat=4,rounds=rounds)
    return {k:[round(t/calls,4) for t in times] for k,times in rows.items()}


def launches(fn):
    fn()
    torch.cuda.synchronize()
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                            torch.profiler.ProfilerActivity.CUDA]) as p:
        fn()
        torch.cuda.synchronize()
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp)/'profile.json'
        p.export_chrome_trace(str(path))
        trail=json.loads(path.read_text())['traceEvents']
    return [dict(name=e['name'][:105],grid=e['args']['grid'],block=e['args']['block'],
                 regs=e['args'].get('registers per thread'),time=e.get('dur'))
            for e in trail if e.get('cat')=='kernel']


def diff(x,y):
    return (x.double()-y.double()).abs().max().item()
