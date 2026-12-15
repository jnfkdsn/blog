#blocked = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [2], order = [0]}>
#blocked1 = #ttg.blocked<{sizePerThread = [2], threadsPerWarp = [32], warpsPerCTA = [2], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 2 : i32, ttg.shared = 512 : i32, ttg.target = "cuda:89", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @conflict(%arg0: tensor<128xf32, #blocked>, %arg1: tensor<128xf32, #blocked1>) -> tensor<128xf32, #blocked> {
    %0 = ttg.convert_layout %arg1 {allocation.offset = 0 : i32} : tensor<128xf32, #blocked1> -> tensor<128xf32, #blocked>
    %1 = arith.addf %arg0, %0 : tensor<128xf32, #blocked>
    tt.return %1 : tensor<128xf32, #blocked>
  }
}

