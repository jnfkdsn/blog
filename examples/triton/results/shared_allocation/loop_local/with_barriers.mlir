#blocked = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:89", "ttg.threads-per-warp" = 32 : i32} {
  tt.func @loop_local(%arg0: tensor<128xf32, #blocked>, %arg1: tensor<128xf32, #blocked>, %arg2: index) -> tensor<128xf32, #blocked> {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %cst = arith.constant dense<0.000000e+00> : tensor<128xf32, #blocked>
    %0 = scf.for %arg3 = %c0 to %arg2 step %c1 iter_args(%arg4 = %cst) -> (tensor<128xf32, #blocked>) {
      ttg.barrier local
      %1 = ttg.local_alloc %arg0 : (tensor<128xf32, #blocked>) -> !ttg.memdesc<128xf32, #shared, #smem, mutable>
      ttg.barrier local
      %2 = ttg.local_load %1 : !ttg.memdesc<128xf32, #shared, #smem, mutable> -> tensor<128xf32, #blocked>
      ttg.barrier local
      %3 = ttg.local_alloc %arg1 : (tensor<128xf32, #blocked>) -> !ttg.memdesc<128xf32, #shared, #smem, mutable>
      ttg.barrier local
      %4 = ttg.local_load %3 : !ttg.memdesc<128xf32, #shared, #smem, mutable> -> tensor<128xf32, #blocked>
      %5 = arith.addf %2, %4 : tensor<128xf32, #blocked>
      %6 = arith.addf %arg4, %5 : tensor<128xf32, #blocked>
      scf.yield %6 : tensor<128xf32, #blocked>
    }
    tt.return %0 : tensor<128xf32, #blocked>
  }
}

