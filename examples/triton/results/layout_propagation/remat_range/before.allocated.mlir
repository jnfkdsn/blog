#blocked = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [2], order = [0]}>
#blocked1 = #ttg.blocked<{sizePerThread = [2], threadsPerWarp = [32], warpsPerCTA = [2], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 2 : i32, ttg.shared = 512 : i32, ttg.target = "cuda:89", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @remat_range(%arg0: i32) -> (tensor<128xi32, #blocked>, tensor<128xi32, #blocked1>) {
    %0 = tt.make_range {end = 128 : i32, start = 0 : i32} : tensor<128xi32, #blocked>
    %1 = tt.splat %arg0 : i32 -> tensor<128xi32, #blocked>
    %2 = arith.addi %0, %1 : tensor<128xi32, #blocked>
    %3 = ttg.convert_layout %2 {allocation.offset = 0 : i32} : tensor<128xi32, #blocked> -> tensor<128xi32, #blocked1>
    tt.return %2, %3 : tensor<128xi32, #blocked>, tensor<128xi32, #blocked1>
  }
}

