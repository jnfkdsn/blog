"""Event spans and synchronized wall spans. All rows have 256 FP32 values."""
import json
import time
from datetime import datetime
import torch
from runner import WIDTH, Native, data

def timing(native, calls, repeat, rounds=16):
    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    stream = torch.cuda.current_stream()
    start.record()
    for kind,x,n,y in calls.values():
        native.call(kind,x,n,y,repeat)
    end.record()
    end.synchronize()
    samples = {name:[] for name in calls}
    for i in range(rounds):
        # Alternate forward and reverse order; every timing has its own fence.
        for name in (list(calls) if i%2==0 else list(reversed(calls))):
            args = calls[name]
            stream.synchronize()
            t0 = time.perf_counter_ns()
            start.record()
            native.call(*args, repeat)
            end.record()
            end.synchronize()
            elapsed_ns = time.perf_counter_ns() - t0
            samples[name].append([round(start.elapsed_time(end)*1000/repeat,6),
                                  round(elapsed_ns/1000/repeat,6)])
    return dict(repeat=repeat, samples=samples)


def calibrate(native):
    m = 131072
    x = data(m,0,WIDTH)
    x.fill_(0.5)
    out = torch.empty_like(x)
    n = torch.full((m,),WIDTH,device=x.device,dtype=torch.int32)
    native.call(-1,x,n,out)
    assert torch.equal(x,out)
    # 1,048,576 independent accumulators. 128 FMAs per value.
    size = 4096
    calc = (-2,x[:size],n[:size],out[:size])
    native.call(*calc)
    expected = torch.tensor(0.5,dtype=torch.float32)
    for _ in range(128):
        expected = expected * 0.9999 + 1.
    assert (out[:size]-float(expected)).abs().max()<1e-3
    return dict(copy_bytes=m*WIDTH*8,flops=size*WIDTH*128*2,
                **timing(native,{'copy':(-1,x,n,out),'fma':calc},6))


def reduction(native, m, repeat):
    n=torch.full((m,),WIDTH,device="cuda",dtype=torch.int32)
    # Keep input values non-constant, every element/sum is exactly representable.
    row_ids=torch.arange(m,device="cuda",dtype=torch.float32)[:,None] % 31
    values=row_ids + torch.arange(WIDTH,device="cuda",dtype=torch.float32)
    ref=row_ids[:,0]*WIDTH + (WIDTH-1)*WIDTH//2
    x=data(m,0,WIDTH)
    shifted=data(m,1,WIDTH)
    x.copy_(values)
    shifted.copy_(values)
    del values
    calls={name:(k,src,n,torch.full_like(ref,torch.nan))
           for name,k,src in [('w1',1,x),('shift',1,shifted),('w4',4,x)]}
    for args in calls.values():
        native.call(*args)
        assert torch.equal(args[-1],ref)
    record=timing(native,calls,repeat)
    assert all(torch.equal(t[-1],ref) for t in calls.values())
    return record


if __name__ == "__main__":
    env=torch.cuda.get_device_properties(0)
    if torch.cuda.mem_get_info()[0] < (1024<<20):
        raise SystemExit("This sweep needs 1 GiB free (including temporary storage).")
    native=Native()
    meta=dict(device=env.name, sms=env.multi_processor_count, l2=env.L2_cache_size,
              torch=str(torch.__version__), date=datetime.now().date().isoformat(),
              resources={w:native.resources(w,0) for w in (1,4)})
    cal=calibrate(native)
    rows={m:reduction(native,m,k) for m,k in
          [(8,300),(4096,150),(65536,10),(131072,6),(98304,8)]}
    single=reduction(native,8,1)
    print(json.dumps(dict(env=meta,cal=cal,rows=rows,single=single),indent=1))
