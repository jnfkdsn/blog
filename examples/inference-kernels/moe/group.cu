// One logical job computes 16 by 32 outputs. The schedule is independent of the tile.
#include <cuda_runtime.h>

__device__ unsigned long long stamp() {
    unsigned long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t) :: "memory");
    return t;
}

template<int POLICY, bool LOG>
__global__ void grouped(const float* X, const float* W, float* Y, const int4* jobs,
                        int length, int* head, unsigned long long* events) {
    __shared__ int begin;
    __shared__ float A[16][16], B[32][17];
    const int i = threadIdx.y, j = threadIdx.x;
    const bool leader = !i && !j;
    const int worker = blockIdx.x, P = gridDim.x;
    const int per = (length + P - 1) / P;
    constexpr int width = POLICY == 4 ? 4 : 1;
    for (int round = 0; ; ++round) {
        if (leader) {
            if constexpr (POLICY == 0) begin = worker * per + round;
            else if constexpr (POLICY == 1) begin = worker + P * round;
            else begin = atomicAdd(head, width);
        }
        __syncthreads();
        int first = begin;
        if (first >= length || (POLICY == 0 && round >= per)) break;
        for (int id = first; id < min(length, first + width); ++id) {
            auto log = events + 5 * id;
            if (LOG && leader) {
                unsigned sm;
                asm volatile("mov.u32 %0, %%smid;" : "=r"(sm));
                log[0] = worker; log[1] = sm; log[2] = first; log[3] = stamp();
            }
            if constexpr (LOG) __syncthreads();
            const int4 task = jobs[id];
            const int row = task.y + i, col = task.w * 32 + j;
            float u = 0, v = 0;
            for (int h = 0; h < 512; h += 16) {
                A[i][j] = i < task.z ? X[row*512+h+j] : 0;
                #pragma unroll
                for (int a = 0; a < 32; a += 16)
                    B[i+a][j] = W[((task.x*256+task.w*32+i+a)*512)+h+j];
                __syncthreads();
                #pragma unroll
                for (int k = 0; k < 16; ++k) {
                    u += A[i][k]*B[j][k];
                    v += A[i][k]*B[j+16][k];
                }
                __syncthreads();
            }
            if (i < task.z) {
                Y[row*256+col] = u;
                Y[row*256+col+16] = v;
            }
            __syncthreads();
            if (LOG && leader) log[4] = stamp();
        }
    }
}

extern "C" int launch(int policy, int trace, int length, const float* x, const float* w,
                      float* y, const int4* jobs, int* head, unsigned long long* log, cudaStream_t s) {
    auto f = trace ? grouped<0,true> : grouped<0,false>;
    if (policy == 1) f = trace ? grouped<1,true> : grouped<1,false>;
    if (policy == 2) f = trace ? grouped<2,true> : grouped<2,false>;
    if (policy == 4) f = trace ? grouped<4,true> : grouped<4,false>;
    f<<<24,dim3(16,16),0,s>>>(x,w,y,jobs,length,head,log);
    return cudaGetLastError();
}
