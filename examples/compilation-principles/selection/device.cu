// Two ways to hand a stable selection to a real consumer.
// nvcc -std=c++17 -arch=sm_89 -O2 device.cu -o runs/device
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <vector>

#define CUDA(call) do { cudaError_t rc = (call); if (rc != cudaSuccess) { \
    std::fprintf(stderr, "%s: %s\n", #call, cudaGetErrorString(rc)); \
    std::exit(1); } } while (0)

static void check(bool ok) {
    if (!ok) { std::fprintf(stderr, "mismatch\n"); std::exit(2); }
}

struct Record { int origin, value; };

template<int B>
__global__ void scan_blocks(const int* in, int n, int* prefix, int* totals) {
    static_assert(B > 0 && (B & (B - 1)) == 0);
    __shared__ int tree[B];
    int t = threadIdx.x, i = blockIdx.x * B + t;
    tree[t] = i < n ? in[i] : 0;
    __syncthreads();
    for (int h = 1; h < B; h *= 2) {
        int r = (t + 1) * 2 * h - 1;
        if (r < B) tree[r] += tree[r - h];
        __syncthreads();
    }
    if (t == 0) {
        totals[blockIdx.x] = tree[B - 1];
        tree[B - 1] = 0;
    }
    __syncthreads();
    for (int h = B / 2; h > 0; h /= 2) {
        int r = (t + 1) * 2 * h - 1;
        if (r < B) {
            int left = tree[r - h];
            tree[r - h] = tree[r];
            tree[r] += left;
        }
        __syncthreads();
    }
    if (i < n) prefix[i] = tree[t];
}

__global__ void scatter(const int* x, const int* mask, int n, const int* local,
                        const int* bases, Record* out, int capacity, int* error) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n && mask[i]) {
        int j = bases[blockIdx.x] + local[i];
        if (j < 0 || j >= capacity) { atomicExch(error, 1); return; }
        out[j] = {i, x[i]};
    }
}

// An intentionally serial downstream operation on another stream.
// Diagnostic copies below additionally compare every output with a CPU reference.
__global__ void consume(const Record* out, const int* length, int capacity,
                        long long* digest) {
    int m = *length;
    if (m < 0 || m > capacity) { *digest = -1; return; }
    long long sum = 0;
    for (int j = 0; j < m; ++j) sum += (j + 1LL) * (out[j].origin + 1LL);
    *digest = sum;
}

template<class T> T* allocate(int count) {
    T* p = nullptr;
    if (count) CUDA(cudaMalloc(&p, count * sizeof(T)));
    return p;
}

template<int B>
void run(const std::vector<int>& x, const std::vector<int>& mask, bool exact, bool report) {
    check(x.size() == mask.size() && x.size() <= B * B);
    int n = int(x.size());
    for (int bit : mask) check(bit == 0 || bit == 1);
    int blocks = std::max(1, (n + B - 1) / B);
    cudaStream_t produce, use;
    cudaEvent_t ready;
    CUDA(cudaStreamCreateWithFlags(&produce, cudaStreamNonBlocking));
    CUDA(cudaStreamCreateWithFlags(&use, cudaStreamNonBlocking));
    CUDA(cudaEventCreateWithFlags(&ready, cudaEventDisableTiming));
    auto dx = allocate<int>(n), dm = allocate<int>(n), local = allocate<int>(n);
    auto counts = allocate<int>(blocks), bases = allocate<int>(blocks);
    auto length = allocate<int>(1), error = allocate<int>(1);
    auto digest = allocate<long long>(1);
    int capacity = exact ? 0 : n;
    auto out = allocate<Record>(capacity);
    int* host_m;
    CUDA(cudaMallocHost(&host_m, sizeof(int)));
    if (n) {
        CUDA(cudaMemcpyAsync(dx, x.data(), n*sizeof(int), cudaMemcpyHostToDevice, produce));
        CUDA(cudaMemcpyAsync(dm, mask.data(), n*sizeof(int), cudaMemcpyHostToDevice, produce));
    }
    CUDA(cudaMemsetAsync(error, 0, sizeof(int), produce));
    scan_blocks<B><<<blocks,B,0,produce>>>(dm, n, local, counts);
    CUDA(cudaGetLastError());
    scan_blocks<B><<<1,B,0,produce>>>(counts, blocks, bases, length);
    CUDA(cudaGetLastError());
    if (exact) {
        CUDA(cudaMemcpyAsync(host_m, length, sizeof(int), cudaMemcpyDeviceToHost, produce));
        CUDA(cudaStreamSynchronize(produce));
        check(*host_m >= 0 && *host_m <= n);
        capacity = *host_m;
        out = allocate<Record>(capacity);
    }
    scatter<<<blocks,B,0,produce>>>(dx, dm, n, local, bases, out, capacity, error);
    CUDA(cudaGetLastError());
    CUDA(cudaEventRecord(ready, produce));
    CUDA(cudaStreamWaitEvent(use, ready));
    consume<<<1,1,0,use>>>(out, length, capacity, digest);
    CUDA(cudaGetLastError());
    CUDA(cudaStreamSynchronize(use));

    // Verification only. In the capacity version this is the first host read of m.
    if (!exact) CUDA(cudaMemcpy(host_m, length, sizeof(int), cudaMemcpyDeviceToHost));
    int m = *host_m, bad;
    long long actual;
    CUDA(cudaMemcpy(&bad, error, sizeof(int), cudaMemcpyDeviceToHost));
    CUDA(cudaMemcpy(&actual, digest, sizeof(actual), cudaMemcpyDeviceToHost));
    check(!bad && m >= 0 && m <= capacity);
    std::vector<Record> got(m);
    if (m) CUDA(cudaMemcpy(got.data(), out, m * sizeof(Record), cudaMemcpyDeviceToHost));
    int j = 0;
    long long expected = 0;
    for (int i = 0; i < n; ++i) if (mask[i]) {
        check(j < m && got[j].origin == i && got[j].value == x[i]);
        expected += (j + 1LL) * (i + 1LL);
        ++j;
    }
    check(j == m && actual == expected);
    if (report) {
        std::printf("%s B=%d n=%d blocks=%d m=%d capacity=%d host reads m %s digest=%lld\n",
                    exact ? "exact" : "reserve", B, n, blocks, m, capacity,
                    exact ? "before scatter" : "after consumer", actual);
        if (n <= 8) {
            for (auto r : got) std::printf(" (%d,%d)", r.origin, r.value);
            std::printf("\n");
        }
    }
    CUDA(cudaFreeHost(host_m));
    CUDA(cudaFree(dx)); CUDA(cudaFree(dm)); CUDA(cudaFree(local));
    CUDA(cudaFree(counts)); CUDA(cudaFree(bases)); CUDA(cudaFree(length));
    CUDA(cudaFree(error)); CUDA(cudaFree(digest)); CUDA(cudaFree(out));
    CUDA(cudaEventDestroy(ready));
    CUDA(cudaStreamDestroy(produce)); CUDA(cudaStreamDestroy(use));
}

int main() {
    cudaDeviceProp prop;
    CUDA(cudaGetDeviceProperties(&prop, 0));
    std::printf("%s CUDA runtime headers %d\n", prop.name, CUDART_VERSION);
    int tests = 0;
    for (bool exact : {true, false}) {
        run<4>({8,4,8,9,4,7,8}, {1,0,1,1,0,0,1}, exact, true);
        ++tests;
        for (int n : {0,1,127,128,129,300,16383,16384}) {
            std::vector<int> x(n), mask(n);
            for (int mode : {0,1,2,3}) {
                for (int i=0; i<n; ++i) {
                    x[i] = i % 5 - 2;
                    mask[i] = mode < 2 ? mode : mode == 2 ? (i % 3 == 0) : (i == n-1);
                }
                run<128>(x, mask, exact, mode == 2 && (n == 129 || n == 16384));
                ++tests;
            }
        }
    }
    std::printf("%d calls checked against serial selection\n", tests);
}
