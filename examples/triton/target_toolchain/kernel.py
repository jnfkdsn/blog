"""The same affine kernel for the toolchain and runtime experiments."""
import triton
import triton.language as tl


@triton.jit
def affine(x,y,scale,bias,n,BLOCK:tl.constexpr):
    i=tl.program_id(0)*BLOCK+tl.arange(0,BLOCK)
    value=tl.load(x+i,i<n,other=0)
    result=value*scale+bias
    tl.store(y+i,result,i<n)
