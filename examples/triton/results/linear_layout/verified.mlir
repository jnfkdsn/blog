#blocked = #ttg.blocked<{sizePerThread = [1, 2], threadsPerWarp = [4, 8], warpsPerCTA = [2, 1], order = [1, 0]}>
#blocked1 = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [4, 8], warpsPerCTA = [2, 1], order = [1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 2 : i32, ttg.target = "cuda:89", "ttg.threads-per-warp" = 32 : i32} {
  tt.func @change_layout(%arg0: tensor<8x16xf32, #blocked>) -> tensor<8x16xf32, #blocked1> {
    %0 = ttg.convert_layout %arg0 : tensor<8x16xf32, #blocked> -> tensor<8x16xf32, #blocked1>
    tt.return %0 : tensor<8x16xf32, #blocked1>
  }
}

