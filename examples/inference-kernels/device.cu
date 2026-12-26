// Query the same GPU that is used by the single-device Python examples.
#include <cuda_runtime.h>
#include <cstdio>

int main() {
    cudaDeviceProp p{};
    auto err = cudaGetDeviceProperties(&p, 0);
    if (err != cudaSuccess) {
        std::fprintf(stderr, "%s\n", cudaGetErrorString(err));
        return 1;
    }
    std::printf("%s sm_%d%d  SMs %d  warp size %d\n", p.name,p.major,p.minor,
                p.multiProcessorCount,p.warpSize);
    std::printf("per SM: threads %d  blocks %d  registers %d  shared bytes %zu\n",
                p.maxThreadsPerMultiProcessor,p.maxBlocksPerMultiProcessor,
                p.regsPerMultiprocessor,p.sharedMemPerMultiprocessor);
    std::printf("driver reservation per block (bytes) %zu  L2 (bytes) %d\n",
                p.reservedSharedMemPerBlock,p.l2CacheSize);
}
