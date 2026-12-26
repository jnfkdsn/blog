"""Change the working set at fixed launch size. No timers inside the kernel."""
import ctypes as ct
import json
import statistics
import torch
from runner import HERE, check

M, K = 4096, 160
sizes = [1, 4, 8, 16, 32]
gpu = torch.cuda.get_device_properties(0)
cycle = ct.CDLL(str(HERE/"runs"/"cycle.so")).cycle
ptr, i = ct.c_void_p, ct.c_int
cycle.argtypes = [ptr, ptr, ptr, i, i, i, ptr]
stream = torch.cuda.current_stream()
x = torch.empty((max(sizes), M, 256), device="cuda",dtype=torch.float32)
r = torch.arange(M, device="cuda") % 31
for j,values in enumerate(x):
    values.copy_(r[:,None]+torch.arange(256,device="cuda")+j)
n = torch.full((M,),256,device="cuda",dtype=torch.int32)
y = torch.empty((M,),device="cuda",dtype=x.dtype)
assert x.data_ptr()%32==0 and x.is_contiguous()
start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))


def run(arrays,count):
    check(cycle(x.data_ptr(),n.data_ptr(),y.data_ptr(),M,arrays,count,stream.cuda_stream))


def verify(arrays,count):
    ref=(r+(count-1)%arrays)*256 + 255*128
    assert torch.equal(y,ref.float())


for size in sizes:
    # Each array must supply the last result once. Then check the wrap to zero.
    for count in range(1,size+2):
        y.fill_(torch.nan)
        run(size,count)
        verify(size,count)
    start.record()
    run(size,K)
    end.record()
    end.synchronize()
    verify(size,K)
samples={k:[] for k in sizes}
for j in range(16):
    for size in (sizes if j%2==0 else sizes[::-1]):
        run(size,64)
        stream.synchronize()
        start.record()
        run(size,K)
        end.record()
        end.synchronize()
        samples[size].append(start.elapsed_time(end)*1e3/K)
        verify(size,K)
print(json.dumps(dict(device=gpu.name,torch=str(torch.__version__),l2=gpu.L2_cache_size,
                      rows=M,repeat=K,inputs_MiB=4,samples=samples,
                      median_us={n:statistics.median(a) for n,a in samples.items()}),indent=1))
