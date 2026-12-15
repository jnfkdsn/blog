#blocked = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.shared = 1024 : i32, ttg.target = "cuda:89", "ttg.threads-per-warp" = 32 : i32} {
  tt.func @branch_hoisted(%arg0: tensor<128xf32, #blocked>, %arg1: tensor<128xf32, #blocked>, %arg2: i1) -> tensor<128xf32, #blocked> {
    %0 = ttg.local_alloc {allocation.offset = 0 : i32} : () -> !ttg.memdesc<128xf32, #shared, #smem, mutable>
    %1 = ttg.local_alloc {allocation.offset = 512 : i32} : () -> !ttg.memdesc<128xf32, #shared, #smem, mutable>
    %2 = scf.if %arg2 -> (tensor<128xf32, #blocked>) {
      ttg.local_store %arg0, %0 : tensor<128xf32, #blocked> -> !ttg.memdesc<128xf32, #shared, #smem, mutable>
      %3 = ttg.local_load %0 : !ttg.memdesc<128xf32, #shared, #smem, mutable> -> tensor<128xf32, #blocked>
      scf.yield %3 : tensor<128xf32, #blocked>
    } else {
      ttg.local_store %arg1, %1 : tensor<128xf32, #blocked> -> !ttg.memdesc<128xf32, #shared, #smem, mutable>
      %3 = ttg.local_load %1 : !ttg.memdesc<128xf32, #shared, #smem, mutable> -> tensor<128xf32, #blocked>
      scf.yield %3 : tensor<128xf32, #blocked>
    }
    tt.return %2 : tensor<128xf32, #blocked>
  }
}

