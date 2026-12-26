"""Profile launch 65 in the same row_sum<1> sequence as rotate.py.
Every size divides 64. Launch 65 always reads array zero.
With --range measure a group of 160 after 64 warm-up launches instead.
"""
import ctypes as ct
import sys
import torch
from runner import HERE, check

arrays = int(sys.argv[1])
if arrays not in (1, 4, 8, 16, 32):
    raise ValueError("use 1, 4, 8, 16 or 32 arrays")
rows = 4096
lib = ct.CDLL(str(HERE / "runs" / "cycle.so"))
ptr, i = ct.c_void_p, ct.c_int
lib.cycle.argtypes = [ptr, ptr, ptr, i, i, i, ptr]
stream = torch.cuda.current_stream()
# Allocate and initialize the same 128 MiB for every test. Vary the reuse distance only.
x = torch.empty((32, rows, 256), device="cuda", dtype=torch.float32)
r = torch.arange(rows, device="cuda") % 31
for j, values in enumerate(x):
    values.copy_(r[:, None] + torch.arange(256, device="cuda") + j)
n = torch.full((rows,), 256, device="cuda", dtype=torch.int32)
y = torch.full((rows,), torch.nan, device="cuda")
assert x.data_ptr() % 32 == 0 and x.is_contiguous()
stream.synchronize()
def run(count):
    check(lib.cycle(x.data_ptr(), n.data_ptr(), y.data_ptr(), rows, arrays, count, stream.cuda_stream))


if sys.argv[2:] == ['--range']:
    run(64)
    stream.synchronize()
    torch.cuda.profiler.start()
    run(160)
    stream.synchronize()
    torch.cuda.profiler.stop()
    last = 159 % arrays
    print("arrays", arrays, "range of 160")
elif len(sys.argv) == 2:
    run(65)
    last = 0
    print("arrays", arrays, "launch 65")
else:
    raise SystemExit("usage: probe_cycle.py arrays [--range]")
assert torch.equal(y, ((r + last) * 256 + 255 * 128).float())
print("final output correct")
