#blocked = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [2], order = [0]}>
#blocked1 = #ttg.blocked<{sizePerThread = [2], threadsPerWarp = [32], warpsPerCTA = [2], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 2 : i32, ttg.shared = 256 : i32, ttg.target = "cuda:89", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @extension(%arg0: tensor<128xf16, #blocked>) -> tensor<128xf32, #blocked1> {
    %0 = ttg.convert_layout %arg0 {allocation.offset = 0 : i32} : tensor<128xf16, #blocked> -> tensor<128xf16, #blocked1>
    %1 = arith.extf %0 : tensor<128xf16, #blocked1> to tensor<128xf32, #blocked1>
    tt.return %1 : tensor<128xf32, #blocked1>
  }
}

