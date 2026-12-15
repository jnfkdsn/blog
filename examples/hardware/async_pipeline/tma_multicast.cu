// Offline target: nvcc -std=c++17 -arch=sm_90a -cubin tma_multicast.cu
// Launch one 2-CTA cluster, 32 threads/CTA. Map: uint16, W=64,H=16,
// pitch=160 bytes, box={16,4}, no swizzle/interleave. Output: 384 uint16s.
#include <cooperative_groups.h>
#include <cuda.h>
#include <cuda_runtime.h>

extern "C" __global__ void __cluster_dims__(2, 1, 1)
multicast_rows(const __grid_constant__ CUtensorMap map, unsigned short* output) {
    __shared__ __align__(128) unsigned short tile[64];
    __shared__ __align__(8) unsigned long long full;
    unsigned barrier = __cvta_generic_to_shared(&full);
    unsigned destination = __cvta_generic_to_shared(tile);
    auto cluster = cooperative_groups::this_cluster();
    unsigned rank = cluster.block_rank();
    if (threadIdx.x == 0) {
        asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(barrier) : "memory");
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    cluster.sync();
    for (unsigned generation = 0; generation < 3; ++generation) {
        if (threadIdx.x == 0) {
            asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], 128;"
                         :: "r"(barrier) : "memory");
        }
        cluster.sync();
        if (rank == 0 && threadIdx.x == 0) {
            int y = 3 + 4 * generation;
            unsigned short mask = 3;
            asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global."
                         "mbarrier::complete_tx::bytes.multicast::cluster"
                         " [%0], [%1, {%2, %3}], [%4], %5;"
                         :: "r"(destination), "l"(&map), "r"(16), "r"(y),
                            "r"(barrier), "h"(mask) : "memory");
        }
        asm volatile("{ .reg .pred ready; WAIT_TILE: "
                     "mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 ready,[%0],%1; "
                     "@!ready bra WAIT_TILE; }"
                     :: "r"(barrier), "r"(generation & 1u) : "memory");
        for (unsigned i = threadIdx.x; i < 64; i += blockDim.x)
            output[(generation * 2 + rank) * 64 + i] = tile[i];
        cluster.sync();  // All direct readers have finished; both destinations may be reused.
    }
}
