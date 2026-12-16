// Build for Hopper: nvcc -arch=sm_90a hopper_layout_probe.cu -o hopper_layout_probe
// A software writer restarts the XOR pattern. B selects either half of K.
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>

static void check(cudaError_t status) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "%s\n", cudaGetErrorString(status));
        std::exit(1);
    }
}

__global__ void read_panel(float *out, int shift, int k0) {
    __shared__ __align__(1024) unsigned char storage[9216 + 256];
    auto *a = reinterpret_cast<__half *>(storage + shift);
    auto *b = reinterpret_cast<__half *>(storage + 9216);
    int tid = threadIdx.x;
    for (int i = tid; i < 64 * 64; i += 128) {
        int m = i / 64, k = i % 64;
        int slot = (k / 8) ^ (m % 8);
        a[m * 64 + slot * 8 + k % 8] = __int2half_rn(16 * m + k);
    }
    int n = tid / 16, k = tid % 16;
    b[(k / 8) * 64 + n * 8 + k % 8] = __int2half_rn(k == k0 + n);
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    __syncthreads();

    unsigned long long origin = __cvta_generic_to_shared(a);
    unsigned long long phase = (origin >> 7) & 7;
    unsigned long long da = (1ull<<62) | (phase<<49) | (64ull<<32) |
                            (1ull<<16) | (origin>>4);
    unsigned long long db = (16ull<<32) | (8ull<<16) | (__cvta_generic_to_shared(b)>>4);
    float d[4];
    asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
    asm volatile("{ .reg .pred use_old; setp.ne.u32 use_old, 0, 0;\n"
                 "wgmma.mma_async.sync.aligned.m64n8k16.f32.f16.f16 "
                 "{%0,%1,%2,%3},%4,%5,use_old,1,1,0,0; }"
                 : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
                 : "l"(da), "l"(db) : "memory");
    asm volatile("wgmma.commit_group.sync.aligned;\n"
                 "wgmma.wait_group.sync.aligned 0;" ::: "memory");
    for (int j = 0; j < 4; ++j) out[4*tid+j] = d[j];
}

int main() {
    cudaDeviceProp device{};
    check(cudaGetDeviceProperties(&device, 0));
    if (device.major != 9 || device.minor != 0) {
        std::fprintf(stderr, "This numerical check requires a Hopper sm_90a target.\n");
        return 77;
    }
    float *out;
    check(cudaMalloc(&out, 512*sizeof(float)));
    float result[512];
    for (int shift = 0; shift <= 128; shift += 128) {
        for (int k0 = 0; k0 <= 8; k0 += 8) {
            read_panel<<<1,128>>>(out, shift, k0);
            check(cudaGetLastError());
            check(cudaMemcpy(result, out, sizeof(result), cudaMemcpyDeviceToHost));
            for (int tid = 0; tid < 128; ++tid) {
                for (int j = 0; j < 4; ++j) {
                    int row = (tid/32)*16 + (tid%32)/4 + (j/2)*8;
                    int col = 2*(tid%4) + j%2;
                    int expected = 16*row + k0 + col;
                    if (result[4*tid+j] != expected) {
                        std::fprintf(stderr, "shift=%d k0=%d D[%d,%d]: got %g expected %d\n",
                                     shift, k0, row, col, result[4*tid+j], expected);
                        return 1;
                    }
                }
            }
            std::printf("shift=%d k0=%d: 512 FP32 outputs match\n", shift, k0);
        }
    }
    check(cudaFree(out));
}
