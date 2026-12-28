"""Move only reuse fences. Run in a new process, one GPU, native BF16."""

import json
import os
from pathlib import Path
from time import perf_counter_ns
import torch
from safetensors import safe_open

out = Path(os.environ["RUN_DIR"])
rev = "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"
n = 16


def summarize(path):
    # Keep the device clock of each activity, relative to the first transfer.
    ev = json.loads(path.read_text())["traceEvents"]
    tracks = {"in": [], "mm": [], "out": []}
    for e in ev:
        if e.get("cat") == "kernel":
            k = "mm"
        elif e.get("cat") == "gpu_memcpy":
            k = "in" if "HtoD" in e["name"] else "out"
            assert k == "in" or "DtoH" in e["name"]
        else:
            continue
        a = e["args"]
        tracks[k].append((e["ts"], e["dur"], a["stream"], a.get("bytes")))
    start = min(t for t, *_ in tracks["in"])
    return {
        k: [[round(t - start, 3), dt, s, b] for t, dt, s, b in sorted(items)]
        for k, items in tracks.items()
    }


@torch.no_grad()
def run(weight, rows):
    size = (rows, 2048)
    src = [torch.randn(size, dtype=torch.bfloat16, pin_memory=True) for _ in range(n)]
    dst = [torch.empty_like(a, pin_memory=True) for a in src]
    x, y = [[torch.empty_like(src[0], device="cuda") for _ in range(3)] for _ in range(2)]
    upload, compute, download = [torch.cuda.Stream() for _ in range(3)]
    # Each event belongs to exactly one batch in a group.
    begin, end = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
    ready, used, free = [[torch.cuda.Event() for _ in range(n)] for _ in range(3)]
    ref = [(a.cuda() @ weight.T).cpu() for a in src]
    torch.cuda.synchronize()
    modes = dict(
        serial=(1, False), pair=(2, False), split=(2, True), triple=(3, False), ahead=(2, True)
    )

    def submit(mode):
        count, separate = modes[mode]
        before = perf_counter_ns()
        begin.record(upload)

        def copy_input(i):
            slot, prev = i % count, i - count
            with torch.cuda.stream(upload):
                if prev >= 0:
                    upload.wait_event(used[prev] if separate else free[prev])
                x[slot].copy_(src[i], non_blocking=True)
                ready[i].record()

        if mode == "ahead":
            copy_input(0)
        for i in range(n):
            slot, prev = i % count, i - count
            if mode != "ahead":
                copy_input(i)
            with torch.cuda.stream(compute):
                compute.wait_event(ready[i])
                if separate and prev >= 0:
                    compute.wait_event(free[prev])
                torch.mm(x[slot], weight.T, out=y[slot])
                used[i].record()
            if mode == "ahead" and i + 1 < n:
                copy_input(i + 1)
            with torch.cuda.stream(download):
                download.wait_event(used[i])
                dst[i].copy_(y[slot], non_blocking=True)
                free[i].record()
        end.record(download)
        end.synchronize()
        return [begin.elapsed_time(end) * 1000, (perf_counter_ns() - before) / 1000]

    def check():
        assert all(torch.equal(a, b) for a, b in zip(dst, ref, strict=True))

    logs = {}
    for name in modes:
        for _ in range(3):
            submit(name)
        check()
        for a in dst:
            a.fill_(float("nan"))
        with torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
        ) as prof:
            submit(name)
        check()
        file = out / f"{rows}-{name}.trace"
        prof.export_chrome_trace(str(file))
        logs[name] = summarize(file)
        assert len(logs[name]["mm"]) >= n and all(e[1] > 0 for e in logs[name]["mm"])
        assert all(len(logs[name][k]) == n for k in ("in", "out"))
        assert all(e[3] == rows * 2048 * 2 for k in ("in", "out") for e in logs[name][k])
    # No tracing or output analysis between the two timing events.
    times = {k: [] for k in modes}
    keys = list(modes)
    for i in range(20):
        shift = i % len(keys)
        for k in keys[shift:] + keys[:shift]:
            times[k].append(submit(k))
    check()
    return dict(rows=rows, calls=n, us=times, trace=logs)


if __name__ == "__main__":
    out.mkdir(exist_ok=True, parents=True)
    torch.manual_seed(116)
    path = Path(os.environ["Q3"])
    key = "model.layers.0.self_attn.o_proj.weight"
    index = json.loads((path / "model.safetensors.index.json").read_text())
    with safe_open(path / index["weight_map"][key], framework="pt", device="cpu") as file:
        weight = file.get_tensor(key).to(device="cuda", dtype=torch.bfloat16)
    assert weight.shape == (2048, 2048)
    result = dict(
        weight=key,
        revision=rev,
        gpu=torch.cuda.get_device_name(),
        torch=str(torch.__version__),
        suites=[run(weight, r) for r in (128, 1024)],
    )
    with (out / "lane.json").open("x") as f:
        json.dump(result, f, ensure_ascii=False, separators=(",", ":"))
        f.write("\n")
    for batch in result["suites"]:
        print(batch["rows"], {k: len(ev["mm"]) for k, ev in batch["trace"].items()})
