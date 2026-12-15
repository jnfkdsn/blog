#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0]}>
#reg = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [4, 8], warpsPerCTA = [4, 1], order = [1, 0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32, "ttg.num-ctas" = 1 : i32, ttg.target = "cuda:89"} {
  tt.func @reuse(%x: tensor<32x32xf32, #reg>, %y: tensor<16x32xf32, #reg>, %z: tensor<32x32xf32, #reg>) -> (tensor<32x32xf32, #reg>, tensor<16x32xf32, #reg>, tensor<32x32xf32, #reg>) {
    %a = ttg.local_alloc %x : (tensor<32x32xf32, #reg>) -> !ttg.memdesc<32x32xf32, #shared, #smem, mutable>
    %b = ttg.local_alloc %y {alignment = 8192 : i32} : (tensor<16x32xf32, #reg>) -> !ttg.memdesc<16x32xf32, #shared, #smem, mutable>
    %u = ttg.local_load %a : !ttg.memdesc<32x32xf32, #shared, #smem, mutable> -> tensor<32x32xf32, #reg>
    %c = ttg.local_alloc %z : (tensor<32x32xf32, #reg>) -> !ttg.memdesc<32x32xf32, #shared, #smem, mutable>
    %v = ttg.local_load %b : !ttg.memdesc<16x32xf32, #shared, #smem, mutable> -> tensor<16x32xf32, #reg>
    %w = ttg.local_load %c : !ttg.memdesc<32x32xf32, #shared, #smem, mutable> -> tensor<32x32xf32, #reg>
    tt.return %u, %v, %w : tensor<32x32xf32, #reg>, tensor<16x32xf32, #reg>, tensor<32x32xf32, #reg>
  }
}
