#blocked = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [4, 8], warpsPerCTA = [4, 1], order = [1, 0]}>
#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0]}>
#shared1 = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0, 1]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:89", "ttg.threads-per-warp" = 32 : i32} {
  tt.func @early(%arg0: tensor<16x32xf32, #blocked>) -> (tensor<32x16xf32, #blocked>, tensor<16x32xf32, #blocked>) {
    %0 = ttg.local_alloc %arg0 : (tensor<16x32xf32, #blocked>) -> !ttg.memdesc<16x32xf32, #shared, #smem, mutable>
    %1 = ttg.memdesc_trans %0 {order = array<i32: 1, 0>} : !ttg.memdesc<16x32xf32, #shared, #smem, mutable> -> !ttg.memdesc<32x16xf32, #shared1, #smem, mutable>
    %2 = ttg.local_load %1 : !ttg.memdesc<32x16xf32, #shared1, #smem, mutable> -> tensor<32x16xf32, #blocked>
    %3 = ttg.local_alloc %arg0 : (tensor<16x32xf32, #blocked>) -> !ttg.memdesc<16x32xf32, #shared, #smem, mutable>
    %4 = ttg.local_load %3 : !ttg.memdesc<16x32xf32, #shared, #smem, mutable> -> tensor<16x32xf32, #blocked>
    tt.return %2, %4 : tensor<32x16xf32, #blocked>, tensor<16x32xf32, #blocked>
  }
  tt.func @late(%arg0: tensor<16x32xf32, #blocked>) -> (tensor<32x16xf32, #blocked>, tensor<16x32xf32, #blocked>) {
    %0 = ttg.local_alloc %arg0 : (tensor<16x32xf32, #blocked>) -> !ttg.memdesc<16x32xf32, #shared, #smem, mutable>
    %1 = ttg.memdesc_trans %0 {order = array<i32: 1, 0>} : !ttg.memdesc<16x32xf32, #shared, #smem, mutable> -> !ttg.memdesc<32x16xf32, #shared1, #smem, mutable>
    %2 = ttg.local_alloc %arg0 : (tensor<16x32xf32, #blocked>) -> !ttg.memdesc<16x32xf32, #shared, #smem, mutable>
    %3 = ttg.local_load %1 : !ttg.memdesc<32x16xf32, #shared1, #smem, mutable> -> tensor<32x16xf32, #blocked>
    %4 = ttg.local_load %2 : !ttg.memdesc<16x32xf32, #shared, #smem, mutable> -> tensor<16x32xf32, #blocked>
    tt.return %3, %4 : tensor<32x16xf32, #blocked>, tensor<16x32xf32, #blocked>
  }
}

