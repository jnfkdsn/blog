// FP32. The launcher checks row bounds, stride and int32 offsets in Python.
#include <cuda_runtime.h>

// Baseline: thread r owns all the work on row r.
__global__ void serial(const float *x, const int *n, int stride, float *y, int rows) {
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows) return;
    float total = 0;
    for (int j = 0; j < n[r]; ++j)
        total += x[r * stride + j];
    y[r] = total;
}

// Every lane participates. Only lane 0 receives the whole sum.
__device__ float warp_sum(float part) {
    for (int d = 16; d > 0; d /= 2)
        part += __shfl_down_sync(0xffffffffu, part, d);
    return part;
}

template<int Warps>
__global__ void row_sum(const float *x, const int *n, int stride, float *y) {
    int r = blockIdx.x, t = threadIdx.x;
    int lane = t % 32, warp = t / 32;
    float part = 0;
    for (int j = t; j < n[r]; j += 32 * Warps)
        part += x[r * stride + j];
    part = warp_sum(part);

    if constexpr (Warps > 1) {
        __shared__ float subtotal[Warps];
        if (lane == 0) subtotal[warp] = part;
        __syncthreads();
        if (warp == 0)
            part = warp_sum(lane < Warps ? subtotal[lane] : 0.f);
    }
    if (t == 0) y[r] = part;
}

// Two calibration workloads. Each input and output has the same length.
__global__ void copy_values(const float *x, float *y) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    y[t] = x[t];
}

__global__ void repeated_fma(const float *x, float *y, int count, float gain) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    float a[8];
    #pragma unroll
    for (int i=0; i<8; ++i) a[i] = x[t+i*count];
    for (int j=0; j<128; ++j) {
        #pragma unroll
        for (int i=0; i<8; ++i) a[i] = __fmaf_rn(a[i], gain, 1.f);
    }
    #pragma unroll
    for (int i=0; i<8; ++i) y[t+i*count] = a[i];
}

// kind=0: serial, 1/4: warps per row, -1/-2: calibration.
// Repeats are separate launches on the caller's stream, not an inner reduction loop.
extern "C" int launch(int kind, const float *x, const int *n, int stride, float *y,
                      int rows, int repeat, cudaStream_t stream) {
    for (int i=0; i<repeat; ++i) {
        switch (kind) {
            case 0: serial<<<(rows+127)/128,128,0,stream>>>(x,n,stride,y,rows); break;
            case 1: row_sum<1><<<rows,32,0,stream>>>(x,n,stride,y); break;
            case 4: row_sum<4><<<rows,128,0,stream>>>(x,n,stride,y); break;
            case -1: copy_values<<<rows,256,0,stream>>>(x,y); break;
            case -2: repeated_fma<<<rows/8,256,0,stream>>>(x,y,rows*32,0.9999f); break;
            default: return int(cudaErrorInvalidValue);
        }
    }
    return int(cudaGetLastError());
}

// Ask about occupancy for this binary. Extra bytes model a reservation, not a timing.
extern "C" int limits(int w, int extra, int *report) {
    cudaFuncAttributes attr;
    const void *fn = w == 1 ? (const void*)row_sum<1> : (const void*)row_sum<4>;
    auto err = cudaFuncGetAttributes(&attr, fn);
    if (err != cudaSuccess) return int(err);
    report[0] = attr.numRegs;
    report[1] = attr.sharedSizeBytes;
    return int(cudaOccupancyMaxActiveBlocksPerMultiprocessor(report+2, fn, w*32, extra));
}
