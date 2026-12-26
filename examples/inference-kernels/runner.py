"""Common input and CUDA adapter. No model downloads. One CUDA device per process."""
from pathlib import Path
import ctypes as ct
import torch

HERE = Path(__file__).resolve().parent
WIDTH = 256
LENGTHS = [0, 1, 31, 32, 33, 97, 251, 256]


def data(rows, offset, stride):
    # Include offset even if the last row is full and there is no padding.
    if not (rows > 0 and offset >= 0 and stride >= WIDTH and rows * stride < 2**31):
        raise ValueError("bad layout")
    backing = torch.full(((rows-1)*stride + WIDTH + offset,), torch.nan,
                         dtype=torch.float32, device='cuda')
    return backing.as_strided((rows, WIDTH), (stride, 1), offset)


def fixture(offset=0, stride=256, lengths=LENGTHS):
    if not lengths or min(lengths)<0 or max(lengths)>WIDTH or len(lengths)>32:
        raise ValueError("use 1..32 test rows, 0..256 valid values")
    lengths_d = torch.tensor(lengths, dtype=torch.int32, device="cuda")
    x = data(len(lengths), offset, stride)
    for row,n in enumerate(lengths):
        x[row,:n] = 512*row + torch.arange(1,n+1,device="cuda")
    exact = [512*r*n + n*(n+1)//2 for r,n in enumerate(lengths)]
    ref = torch.tensor(exact, dtype=x.dtype, device=x.device)
    assert int(x.data_ptr()) % 32 == 4*(offset%8)
    return x, lengths_d, ref


def check(err):
    if err:
        raise RuntimeError(f"CUDA error {err}")


class Native:
    def __init__(self):
        self.lib = ct.CDLL(str(HERE/"runs"/"rows.so"))
        ptr, i = ct.c_void_p, ct.c_int
        self.lib.launch.argtypes = [i,ptr,ptr,i,ptr,i,i,ptr]
        self.lib.limits.argtypes = [i,i,ct.POINTER(i)]

    def call(self, kind, x, n, y, repeat=1):
        # Only called on inputs made here. All three arrays must remain live.
        assert x.is_cuda and x.device == n.device == y.device == torch.cuda.current_stream().device
        assert x.dtype == y.dtype == torch.float32 and n.dtype == torch.int32
        assert n.is_contiguous() and y.is_contiguous() and x.stride(1)==1
        assert x.shape == (n.numel(), WIDTH) and x.stride(0)>=WIDTH and repeat>0
        if kind<0:
            assert x.is_contiguous() and y.shape == x.shape and x.size(0)%8==0
        else:
            assert y.shape == n.shape
        check(self.lib.launch(kind,x.data_ptr(),n.data_ptr(),x.stride(0),y.data_ptr(),
                              x.size(0),repeat,torch.cuda.current_stream().cuda_stream))

    def resources(self, warps, extra):
        out=(ct.c_int*3)()
        check(self.lib.limits(warps,extra,out))
        return list(out)


def check_native():
    native = Native()
    for offset,stride in [(0,256),(1,256),(1,257)]:
        x,n,ref=fixture(offset,stride)
        for kind in (0,1,4):
            y=torch.full_like(ref,torch.nan)
            native.call(kind,x,n,y)
            assert torch.equal(y,ref)
        print(offset,stride, "row starts mod32", [v.data_ptr()%32 for v in x], "sums",y.int().tolist())
    print('warps extra_bytes regs/thread static_shared_B blocks/SM')
    for warps in [1,4]:
        for extra in [0,16384]:
            print(warps,extra,*native.resources(warps, extra))


if __name__=='__main__':
    check_native()
