// Compile for sm_89 twice, once with --maxrregcount=32.
// A fixed-size launch uses 128 threads per CTA and 64 disjoint planes per CTA.
extern "C" __global__ void update_planes(const float *input, float *output, int rounds) {
    constexpr int planes = 64;
    const int base = blockIdx.x * blockDim.x * planes + threadIdx.x;
    float v[planes];
    #pragma unroll
    for (int p = 0; p < planes; ++p)
        v[p] = input[base + p * blockDim.x];
    #pragma unroll 1
    for (int r = 0; r < rounds; ++r) {
        #pragma unroll
        for (int p = 0; p < planes; ++p)
            v[p] = __fmaf_rn(v[p], 0.998046875f, 0.00390625f);
    }
    #pragma unroll
    for (int p = 0; p < planes; ++p)
        output[base + p * blockDim.x] = v[p];
}
