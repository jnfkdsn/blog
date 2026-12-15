#blocked = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [4, 8], warpsPerCTA = [4, 1], order = [1, 0]}>
#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.shared = 10240 : i32, ttg.target = "cuda:89", "ttg.threads-per-warp" = 32 : i32} {
  tt.func @reuse(%arg0: tensor<32x32xf32, #blocked>, %arg1: tensor<16x32xf32, #blocked>, %arg2: tensor<32x32xf32, #blocked>) -> (tensor<32x32xf32, #blocked>, tensor<16x32xf32, #blocked>, tensor<32x32xf32, #blocked>) {
    %0 = ttg.local_alloc %arg0 {allocation.offset = 0 : i32} : (tensor<32x32xf32, #blocked>) -> !ttg.memdesc<32x32xf32, #shared, #smem, mutable>
    %1 = ttg.local_alloc %arg1 {alignment = 8192 : i32, allocation.offset = 8192 : i32} : (tensor<16x32xf32, #blocked>) -> !ttg.memdesc<16x32xf32, #shared, #smem, mutable>
    %2 = ttg.local_load %0 : !ttg.memdesc<32x32xf32, #shared, #smem, mutable> -> tensor<32x32xf32, #blocked>
    %3 = ttg.local_alloc %arg2 {allocation.offset = 0 : i32} : (tensor<32x32xf32, #blocked>) -> !ttg.memdesc<32x32xf32, #shared, #smem, mutable>
    %4 = ttg.local_load %1 : !ttg.memdesc<16x32xf32, #shared, #smem, mutable> -> tensor<16x32xf32, #blocked>
    %5 = ttg.local_load %3 : !ttg.memdesc<32x32xf32, #shared, #smem, mutable> -> tensor<32x32xf32, #blocked>
    tt.return %2, %4, %5 : tensor<32x32xf32, #blocked>, tensor<16x32xf32, #blocked>, tensor<32x32xf32, #blocked>
  }
}

