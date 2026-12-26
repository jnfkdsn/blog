"""Compare two host submission paths. Use 'trace' under Nsight Systems, 'time' alone."""
import json
import sys
import time
import torch
from runner import HERE, Native, fixture

native = Native()
x, n, ref = fixture(0, 256, [256] * 8)
out = torch.empty_like(ref)
stream = torch.cuda.current_stream()
count = 16


def submit(mode):
    if mode == 'python':
        for _ in range(count):
            native.call(1, x, n, out)
    else:
        native.call(1, x, n, out, count)


def prepare():
    out.fill_(torch.nan)
    stream.synchronize()


modes = ['python', 'cpp']
for mode in modes:
    for _ in range(4):
        prepare()
        submit(mode)
        assert torch.equal(out, ref)

if sys.argv[1:] == ['trace']:
    torch.cuda.profiler.start()
    for mode in modes:
        prepare()
        with torch.cuda.nvtx.range(mode):
            submit(mode)
            stream.synchronize()
        assert torch.equal(out, ref)
    torch.cuda.profiler.stop()
    print("both final outputs correct")
elif sys.argv[1:] == ['kineto']:
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                            torch.profiler.ProfilerActivity.CUDA]) as p:
        for mode in modes:
            prepare()
            with torch.profiler.record_function(mode):
                submit(mode)
                stream.synchronize()
            assert torch.equal(out, ref)
    p.export_chrome_trace(str(HERE/'runs'/'submit.json'))
elif sys.argv[1:] == ['time']:
    samples = {key: [] for key in modes}
    for k in range(32):
        for mode in modes if k % 2 == 0 else modes[::-1]:
            prepare()
            t = time.perf_counter_ns()
            submit(mode)
            stream.synchronize()
            samples[mode].append((time.perf_counter_ns() - t) / 1000)
            assert torch.equal(out, ref)
    print(json.dumps(dict(device=torch.cuda.get_device_name(), torch=torch.__version__,
                          launches=count, wall_us=samples), indent=2))
else:
    raise SystemExit("use submit.py trace, kineto or time")
