"""GPU timeline and separate uninstrumented, synchronized step measurements."""
from collections import Counter
import json
import statistics
import time

import torch


def profile(engine, prompts, tag, out):
    from run import add
    from vllm.compilation.counter import compilation_counter as cc

    assert cc.num_aot_artifacts_loaded == 1 and cc.num_aot_compiles == 0
    timings = {}
    device = {}

    def start(case):
        assert engine.reset_prefix_cache()
        if case == "long":
            add(engine, "C", list(range(300, 460)), 2)
        else:
            add(engine, "A", prompts["A"], 2)
            add(engine, "B", prompts["B"])
        torch.cuda.synchronize()

    def finish(first, second):
        assert len(second) == 1 and second[0].finished
        assert all(o.num_cached_tokens == 0 for o in first)
        return list(second[0].outputs[0].token_ids)

    for case in ("pair", "long"):
        for _ in range(4):
            start(case)
            ref = finish(engine.step(), engine.step())
        for turn in range(21):
            start(case)
            calls = []
            for phase in ("prompt", "decode"):
                t0 = time.perf_counter_ns()
                result = engine.step()
                torch.cuda.synchronize()
                dt = time.perf_counter_ns() - t0
                calls.append(result)
                timings.setdefault(case + "-" + phase, []).append(dt)
            assert finish(*calls) == ref

    # Profile in a separate pass. Retain times relative to the first GPU activity.
    for case in ("pair", "long"):
        start(case)
        calls = []
        for phase in ("prompt", "decode"):
            key = case + "-" + phase
            with torch.profiler.profile(activities=[
                torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA
            ]) as prof:
                calls.append(engine.step())
                torch.cuda.synchronize()
            prof.export_chrome_trace(str(out / (key + ".json")))
            events = prof.events()
            device_ops = [e for e in events if e.device_type == torch.autograd.DeviceType.CUDA]
            assert device_ops
            t0 = min(e.time_range.start for e in device_ops)
            with (out / (key + ".txt")).open("w") as dest:
                for e in sorted(device_ops, key=lambda x: x.time_range.start):
                    print(round(e.time_range.start - t0, 3), round(e.time_range.elapsed_us(), 3),
                          e.device_resource_id, e.name, file=dest)
            device[key] = dict(
                operations=len(device_ops),
                graph_calls=sum(e.name == "cudaGraphLaunch" for e in events),
                kernels=dict(Counter(e.name for e in device_ops)))
        finish(*calls)

    print(tag, {k: statistics.median(t) / 1e6 for k, t in timings.items()})
    (out / "profile.json").write_text(json.dumps(dict(
        loaded=cc.num_aot_artifacts_loaded, times_ns=timings, device=device), indent=2) + "\n")
