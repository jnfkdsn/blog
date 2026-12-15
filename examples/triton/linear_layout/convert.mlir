// A layout conversion of one 8x16 tensor. This is an IR function,
// not a standalone host-callable GPU kernel.
#src = #ttg.blocked<{sizePerThread = [1, 2], threadsPerWarp = [4, 8], warpsPerCTA = [2, 1], order = [1, 0]}>
#dst = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [4, 8], warpsPerCTA = [2, 1], order = [1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 2 : i32, "ttg.threads-per-warp" = 32 : i32, ttg.target = "cuda:89"} {
  tt.func @change_layout(%x: tensor<8x16xf32, #src>) -> tensor<8x16xf32, #dst> {
    %y = ttg.convert_layout %x : tensor<8x16xf32, #src> -> tensor<8x16xf32, #dst>
    tt.return %y : tensor<8x16xf32, #dst>
  }
}
