// Reuse the row_sum definition. Do the same base address calculation in every run.
#include "rows.cu"

extern "C" int cycle(const float *x, const int *n, float *y, int rows, int arrays,
                     int repeat, cudaStream_t stream) {
    for (int i=0; i<repeat; ++i) {
        int offset = (i % arrays) * rows * 256;
        row_sum<1><<<rows,32,0,stream>>>(x + offset, n, 256, y);
    }
    return int(cudaGetLastError());
}
