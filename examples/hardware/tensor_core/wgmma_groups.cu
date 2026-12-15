// nvcc -arch=sm_90a -cubin wgmma_groups.cu. Exactly 128 threads, one CTA.
// A and B are stored as two K-major, unswizzled 8x8-core arrays.
#include <cuda_fp16.h>
#include <cuda_runtime.h>

struct alignas(128) Slot { __half a[64*16], b[8*16]; };
__device__ int offset(int row, int k) {
    return (row/8)*128+(k/8)*64+(row%8)*8+k%8;
}
__device__ void fill(Slot& s,int part) {
    for(int i=threadIdx.x;i<64*16;i+=128){
        int row=i/16,k=i%16;
        s.a[offset(row,k)]=__int2half_rn(row+part+k);
    }
    int col=threadIdx.x/16,k=threadIdx.x%16;
    s.b[offset(col,k)]=__int2half_rn(k==col?part+1:0);
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    __syncthreads();
}
__device__ unsigned long long desc(__half* input){
    return (__cvta_generic_to_shared(input)>>4) | (8ull<<16) | (16ull<<32);
}
__device__ __forceinline__ void mma(Slot& slot,float (&d)[4],unsigned accumulate){
    asm volatile("{ .reg .pred use_d; setp.ne.u32 use_d,%6,0;"
                 "wgmma.mma_async.sync.aligned.m64n8k16.f32.f16.f16 "
                 "{%0,%1,%2,%3},%4,%5,use_d,1,1,0,0; }"
                 : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3])
                 : "l"(desc(slot.a)),"l"(desc(slot.b)),"r"(accumulate) : "memory");
}
__device__ __forceinline__ void commit() {
    asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
}
template<bool join_first_two>
__device__ __forceinline__ void run_groups(float *out){
    __shared__ Slot slots[2];
    float d[4]={};
    fill(slots[0],0);
    fill(slots[1],1);
    asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
    mma(slots[0],d,0);
    if (!join_first_two) commit();
    mma(slots[1],d,1);
    commit();
    if (join_first_two)
        asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
    else
        asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory");
    __syncthreads();   // Reuse S0 only after every participant passed the wait.
    fill(slots[0],2);
    mma(slots[0],d,1);
    commit();
    asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
    for(int i=0;i<4;++i) out[threadIdx.x*4+i]=d[i];
}

extern "C" __global__ void three_groups(float *out) { run_groups<false>(out); }
extern "C" __global__ void joined_groups(float *out) { run_groups<true>(out); }
