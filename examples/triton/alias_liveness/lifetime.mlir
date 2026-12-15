#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0]}>
#sharedT = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0, 1]}>
#reg = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [4, 8], warpsPerCTA = [4, 1], order = [1, 0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32, "ttg.num-ctas" = 1 : i32, ttg.target = "cuda:89"} {
  tt.func @early(%x: tensor<16x32xf32, #reg>) -> (tensor<32x16xf32, #reg>, tensor<16x32xf32, #reg>) {
    %a = ttg.local_alloc %x : (tensor<16x32xf32, #reg>) -> !ttg.memdesc<16x32xf32, #shared, #smem, mutable>
    %p = ttg.memdesc_trans %a {order = array<i32: 1, 0>} : !ttg.memdesc<16x32xf32, #shared, #smem, mutable> -> !ttg.memdesc<32x16xf32, #sharedT, #smem, mutable>
    %u = ttg.local_load %p : !ttg.memdesc<32x16xf32, #sharedT, #smem, mutable> -> tensor<32x16xf32, #reg>
    %b = ttg.local_alloc %x : (tensor<16x32xf32, #reg>) -> !ttg.memdesc<16x32xf32, #shared, #smem, mutable>
    %v = ttg.local_load %b : !ttg.memdesc<16x32xf32, #shared, #smem, mutable> -> tensor<16x32xf32, #reg>
    tt.return %u, %v : tensor<32x16xf32, #reg>, tensor<16x32xf32, #reg>
  }
  tt.func @late(%x: tensor<16x32xf32, #reg>) -> (tensor<32x16xf32, #reg>, tensor<16x32xf32, #reg>) {
    %a = ttg.local_alloc %x : (tensor<16x32xf32, #reg>) -> !ttg.memdesc<16x32xf32, #shared, #smem, mutable>
    %p = ttg.memdesc_trans %a {order = array<i32: 1, 0>} : !ttg.memdesc<16x32xf32, #shared, #smem, mutable> -> !ttg.memdesc<32x16xf32, #sharedT, #smem, mutable>
    %b = ttg.local_alloc %x : (tensor<16x32xf32, #reg>) -> !ttg.memdesc<16x32xf32, #shared, #smem, mutable>
    %u = ttg.local_load %p : !ttg.memdesc<32x16xf32, #sharedT, #smem, mutable> -> tensor<32x16xf32, #reg>
    %v = ttg.local_load %b : !ttg.memdesc<16x32xf32, #shared, #smem, mutable> -> tensor<16x32xf32, #reg>
    tt.return %u, %v : tensor<32x16xf32, #reg>, tensor<16x32xf32, #reg>
  }
}
