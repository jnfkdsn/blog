#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0]}>
#sharedT = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0, 1]}>
#reg = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [4, 8], warpsPerCTA = [4, 1], order = [1, 0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32, "ttg.num-ctas" = 1 : i32, ttg.target = "cuda:89"} {
  tt.func @origins(%cond: i1, %x: tensor<32x32xf32, #reg>) -> tensor<32x32xf32, #reg> {
    %a = ttg.local_alloc %x : (tensor<32x32xf32, #reg>) -> !ttg.memdesc<32x32xf32, #shared, #smem, mutable>
    %b = ttg.local_alloc %x : (tensor<32x32xf32, #reg>) -> !ttg.memdesc<32x32xf32, #sharedT, #smem, mutable>
    %p = ttg.memdesc_trans %a {order = array<i32: 1, 0>} : !ttg.memdesc<32x32xf32, #shared, #smem, mutable> -> !ttg.memdesc<32x32xf32, #sharedT, #smem, mutable>
    %r = arith.select %cond, %p, %b : !ttg.memdesc<32x32xf32, #sharedT, #smem, mutable>
    %v = ttg.local_load %r : !ttg.memdesc<32x32xf32, #sharedT, #smem, mutable> -> tensor<32x32xf32, #reg>
    tt.return %v : tensor<32x32xf32, #reg>
  }
}
