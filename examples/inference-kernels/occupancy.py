"""4096 rows. Profile one range or run separately to measure paired timings."""
import ctypes as ct
import itertools
import json
import sys
import torch
from runner import HERE, Native, check, data, fixture

rows = 4096
repeat = 150
kinds = ('w1', 'w4', 'independent')
native = Native()
packed = ct.CDLL(str(HERE/'runs/independent.so'))
ptr, i = ct.c_void_p, ct.c_int
packed.independent.argtypes = [ptr,ptr,i,ptr,i,i,ptr]
packed.independent_limits.argtypes = [ct.POINTER(i)]
stream = torch.cuda.current_stream()


def launch(kind, x, n, y, count):
    if kind == 'independent':
        check(packed.independent(x.data_ptr(), n.data_ptr(), x.stride(0), y.data_ptr(),
                                 x.size(0), count, stream.cuda_stream))
    else:
        native.call({'w1': 1, 'w4': 4}[kind], x, n, y, count)


def test():
    # Test residual rows and inactive columns too. Do not include this in a profile.
    lengths = [0,1,31,32,33,97,251,256]
    for size in range(1, len(lengths)+1):
        for offset, stride in [(0,256),(1,256),(1,257)]:
            x, n, ref = fixture(offset, stride, lengths[:size])
            for kind in kinds:
                y = torch.full_like(ref, torch.nan)
                launch(kind, x, n, y, 1)
                assert torch.equal(y, ref)


def run():
    name = sys.argv[1] if len(sys.argv) == 2 else ''
    if name not in (*kinds,'time'):
        raise SystemExit('usage: occupancy.py time|w1|w4|independent')
    if name == 'time':
        test()
    r = torch.arange(rows, dtype=torch.float32, device='cuda') % 31
    x = data(rows,0,256)
    x.copy_(r[:,None]+torch.arange(256,device='cuda'))
    n = torch.full((rows,),256,device='cuda',dtype=torch.int32)
    ref = r * 256 + 255 * 128
    y = torch.full_like(ref,torch.nan)
    if name != 'time':
        launch(name,x,n,y,repeat)
        stream.synchronize()
        torch.cuda.profiler.start()
        launch(name,x,n,y,repeat)
        stream.synchronize()
        torch.cuda.profiler.stop()
        assert torch.equal(y,ref)
        print(name, rows, repeat, 'correct')
        return
    info = {k:native.resources(w,0) for k,w in [('w1',1),('w4',4)]}
    attrs = (i*3)()
    check(packed.independent_limits(attrs))
    info['independent'] = list(attrs)
    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    start.record()
    for key in kinds:
        launch(key,x,n,y,repeat)
        assert torch.equal(y,ref)
    end.record()
    end.synchronize()
    samples = {k:[] for k in kinds}
    orders = list(itertools.permutations(kinds))*3
    for order in orders:
        for key in order:
            y.fill_(torch.nan)
            stream.synchronize()
            start.record()
            launch(key,x,n,y,repeat)
            end.record()
            end.synchronize()
            samples[key].append(start.elapsed_time(end)*1000/repeat)
            assert torch.equal(y,ref)
    print(json.dumps(dict(device=torch.cuda.get_device_name(), torch=str(torch.__version__),
                          resources=info,rows=rows,repeat=repeat,orders=orders,
                          event_us=samples),indent=1))


if __name__ == '__main__':
    run()
