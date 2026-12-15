#blocked = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [2], order = [0]}>
#blocked1 = #ttg.blocked<{sizePerThread = [2], threadsPerWarp = [32], warpsPerCTA = [2], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 2 : i32, ttg.shared = 0 : i32, ttg.target = "cuda:89", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @remat_range(%arg0: i32) -> (tensor<128xi32, #blocked>, tensor<128xi32, #blocked1>) {
    %0 = tt.make_range {end = 128 : i32, start = 0 : i32} : tensor<128xi32, #blocked1>
    %1 = tt.make_range {end = 128 : i32, start = 0 : i32} : tensor<128xi32, #blocked>
    %2 = tt.splat %arg0 : i32 -> tensor<128xi32, #blocked1>
    %3 = tt.splat %arg0 : i32 -> tensor<128xi32, #blocked>
    %4 = arith.addi %0, %2 : tensor<128xi32, #blocked1>
    %5 = arith.addi %1, %3 : tensor<128xi32, #blocked>
    tt.return %5, %4 : tensor<128xi32, #blocked>, tensor<128xi32, #blocked1>
  }
}

