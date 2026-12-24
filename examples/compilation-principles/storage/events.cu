// One score buffer, two readers. Both runs are fully ordered at conflicts.
// The second deliberately asks the copy to read the NEXT version.
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <initializer_list>

static void check(cudaError_t err, const char *what) {
    if (err != cudaSuccess) {
        std::fprintf(stderr, "%s: %s\n", what, cudaGetErrorString(err));
        std::exit(1);
    }
}
#define CUDA(call) check((call), #call)

constexpr int n = 3;
constexpr size_t bytes = n * sizeof(float);

__global__ void score(const float *x, const float *b, float *t) {
    int j = threadIdx.x;   // exactly n threads in one block
    t[j] = x[j] + b[j];
}

__global__ void center(const float *t, float *y) {
    int j = threadIdx.x;
    float high = t[0];
    for (int i = 1; i < n; ++i) high = fmaxf(high, t[i]);
    y[j] = t[j] - high;
}

__global__ void replace(float *t) {
    t[threadIdx.x] = 9;
}

void run(bool late_copy) {
    cudaStream_t producer, compute, copy;
    for (auto s : {&producer, &compute, &copy})
        CUDA(cudaStreamCreateWithFlags(s, cudaStreamNonBlocking));
    cudaEvent_t ready, used, copied, returned, replaced;
    for (auto e : {&ready, &used, &copied, &returned, &replaced})
        CUDA(cudaEventCreateWithFlags(e, cudaEventDisableTiming));

    float *host, *x, *b, *t, *y;
    CUDA(cudaMallocHost(&host, 4 * bytes));
    for (auto ptr : {&x, &b, &t, &y}) CUDA(cudaMalloc(ptr, bytes));
    const float inputs[] = {2, -1, 3, 1, 0, -2};
    for (int j = 0; j < 2*n; ++j) host[j] = inputs[j];
    float *hy = host + 2*n, *ht = host + 3*n;

    CUDA(cudaMemcpyAsync(x, host, bytes, cudaMemcpyHostToDevice, producer));
    CUDA(cudaMemcpyAsync(b, host+n, bytes, cudaMemcpyHostToDevice, producer));
    score<<<1,n,0,producer>>>(x, b, t);                       // P
    CUDA(cudaGetLastError());
    CUDA(cudaEventRecord(ready, producer));

    CUDA(cudaStreamWaitEvent(compute, ready, 0));
    center<<<1,n,0,compute>>>(t, y);                         // C
    CUDA(cudaGetLastError());
    CUDA(cudaEventRecord(used, compute));
    CUDA(cudaMemcpyAsync(hy, y, bytes, cudaMemcpyDeviceToHost, compute)); // Y
    CUDA(cudaEventRecord(returned, compute));

    auto download = [&](cudaEvent_t version) {
        CUDA(cudaStreamWaitEvent(copy, version, 0));
        CUDA(cudaMemcpyAsync(ht, t, bytes, cudaMemcpyDeviceToHost, copy)); // D
        CUDA(cudaEventRecord(copied, copy));
    };
    if (!late_copy) download(ready);
    CUDA(cudaStreamWaitEvent(producer, used, 0));
    if (!late_copy) CUDA(cudaStreamWaitEvent(producer, copied, 0));
    replace<<<1,n,0,producer>>>(t);                          // R
    CUDA(cudaGetLastError());
    CUDA(cudaEventRecord(replaced, producer));
    if (late_copy) download(replaced);

    // The two outputs are ordinary host data only after both copies finish.
    CUDA(cudaEventSynchronize(returned));
    CUDA(cudaEventSynchronize(copied));
    std::printf("%s y=[%.0f %.0f %.0f] t=[%.0f %.0f %.0f]\n",
                late_copy ? "D after R" : "D before R",
                hy[0], hy[1], hy[2], ht[0], ht[1], ht[2]);
    const float scores[] = {3, -1, 1};
    for (int j = 0; j < n; ++j) {
        if (hy[j] != scores[j] - 3 || ht[j] != (late_copy ? 9 : scores[j]))
            std::exit(2);
    }

    CUDA(cudaEventSynchronize(replaced));
    for (auto ptr : {x, b, t, y}) CUDA(cudaFree(ptr));
    CUDA(cudaFreeHost(host));
    for (auto e : {ready, used, copied, returned, replaced})
        CUDA(cudaEventDestroy(e));
    for (auto s : {producer, compute, copy}) CUDA(cudaStreamDestroy(s));
}

int main() {
    cudaDeviceProp prop{};
    CUDA(cudaGetDeviceProperties(&prop, 0));
    std::printf("%s, sm_%d%d\n", prop.name, prop.major, prop.minor);
    run(false);
    run(true);
}
