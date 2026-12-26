// Build this separately. Keep the original rows.so unchanged.
#include "rows.cu"

// Four independent rows per CTA. All lanes of a warp take the same exit.
__global__ void four_rows(const float *x, const int *n, int stride, float *y, int rows) {
    int r = blockIdx.x * 4 + threadIdx.x / 32;
    if (r >= rows) return;
    int lane = threadIdx.x % 32;
    float part = 0;
    for (int j = lane; j < n[r]; j += 32)
        part += x[r * stride + j];
    part = warp_sum(part);
    if (lane == 0) y[r] = part;
}

extern "C" int independent(const float *x, const int *n, int stride, float *y,
                           int rows, int repeat, cudaStream_t stream) {
    for (int i = 0; i < repeat; ++i)
        four_rows<<<(rows + 3) / 4, 128, 0, stream>>>(x, n, stride, y, rows);
    return int(cudaGetLastError());
}

extern "C" int independent_limits(int *out) {
    cudaFuncAttributes attr;
    auto err = cudaFuncGetAttributes(&attr, four_rows);
    if (err != cudaSuccess) return int(err);
    out[0] = attr.numRegs;
    out[1] = attr.sharedSizeBytes;
    return int(cudaOccupancyMaxActiveBlocksPerMultiprocessor(out+2, four_rows, 128, 0));
}
