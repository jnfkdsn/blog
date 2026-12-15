#blocked = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
#blocked1 = #ttg.blocked<{sizePerThread = [4], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:89", "ttg.threads-per-warp" = 32 : i32} {
  tt.func @branch(%arg0: tensor<128xf32, #blocked>, %arg1: tensor<128xf32, #blocked>, %arg2: i1) -> tensor<128xf32, #blocked1> {
    %0 = ttg.local_alloc : () -> !ttg.memdesc<128xf32, #shared, #smem, mutable>
    scf.if %arg2 {
      ttg.local_store %arg0, %0 : tensor<128xf32, #blocked> -> !ttg.memdesc<128xf32, #shared, #smem, mutable>
    } else {
      ttg.local_store %arg1, %0 : tensor<128xf32, #blocked> -> !ttg.memdesc<128xf32, #shared, #smem, mutable>
    }
    ttg.barrier local
    %1 = ttg.local_load %0 : !ttg.memdesc<128xf32, #shared, #smem, mutable> -> tensor<128xf32, #blocked1>
    tt.return %1 : tensor<128xf32, #blocked1>
  }
}

