// One panel pass per (m,n). This isolates cache reuse; it does not compute a GEMM.
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

constexpr int blocks = 24, threads = 128, workers = blocks * threads;
constexpr int words = 96 * workers, rows = 12;

void check(cudaError_t status) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "%s\n", cudaGetErrorString(status));
        std::exit(1);
    }
}

__device__ unsigned read_panel(const unsigned *ptr) {
    unsigned value;
    asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(value) : "l"(ptr));
    return value;
}

__global__ void scan_panels(const unsigned *a, const unsigned *b, unsigned *out,
                            int cols, int height) {
    const int worker = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned sum = 0;
    for (int base = 0; base < rows; base += height)
        for (int n = 0; n < cols; ++n)
            for (int dm = 0; dm < height; ++dm)
                for (int i = worker; i < words; i += workers)
                    sum += read_panel(a + (base + dm) * words + i)
                         * read_panel(b + n * words + i);
    out[worker] = sum;
}

int main(int argc, char **argv) {
    const bool profile = argc == 4 && std::strcmp(argv[1], "--profile") == 0;
    if ((!profile && argc != 2) || (profile && std::atoi(argv[2]) != 1 && std::atoi(argv[2]) != 4)) {
        std::fprintf(stderr, "usage: panel_order 8|48  or  panel_order --profile 1|4 8|48\n");
        return 1;
    }
    int cols = std::atoi(argv[profile ? 3 : 1]);
    if (cols != 8 && cols != 48) return 1;
    std::vector<unsigned> a(rows * words), b(cols * words), results(workers);
    for (int i = 0; i < int(a.size()); ++i) a[i] = 1 + i / words + i % 8;
    for (int i = 0; i < int(b.size()); ++i) b[i] = 1 + i / words + i % 4;
    unsigned *da, *db, *out;
    check(cudaMalloc(&da, a.size() * sizeof(unsigned)));
    check(cudaMalloc(&db, b.size() * sizeof(unsigned)));
    check(cudaMalloc(&out, workers * sizeof(unsigned)));
    check(cudaMemcpy(da, a.data(), a.size()*sizeof(unsigned), cudaMemcpyHostToDevice));
    check(cudaMemcpy(db, b.data(), b.size()*sizeof(unsigned), cudaMemcpyHostToDevice));
    cudaEvent_t start, end;
    check(cudaEventCreate(&start));
    check(cudaEventCreate(&end));
    for (int round = profile ? 0 : -1; round < (profile ? 1 : 5); ++round) {
        for (int j = 0; j < (profile ? 1 : 2); ++j) {
            int height = profile ? std::atoi(argv[2]) : ((round + j + 2) % 2 ? 4 : 1);
            check(cudaEventRecord(start));
            scan_panels<<<blocks, threads>>>(da, db, out, cols, height);
            check(cudaGetLastError());
            check(cudaEventRecord(end));
            check(cudaEventSynchronize(end));
            float ms;
            check(cudaEventElapsedTime(&ms, start, end));
            check(cudaMemcpy(results.data(), out, workers*sizeof(unsigned), cudaMemcpyDeviceToHost));
            for (int w = 0; w < workers; ++w) {
                unsigned expected = (words/workers) * (rows*(rows+1)/2 + rows*(w%8))
                                  * (cols*(cols+1)/2 + cols*(w%4));
                if (results[w] != expected) return 2;
            }
            std::printf("cols=%d height=%d round=%d ms=%.4f\n", cols, height, round, ms);
        }
    }
    check(cudaEventDestroy(start));
    check(cudaEventDestroy(end));
    check(cudaFree(da));
    check(cudaFree(db));
    check(cudaFree(out));
}
