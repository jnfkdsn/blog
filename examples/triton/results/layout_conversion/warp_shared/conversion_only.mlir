#src = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [8, 4], warpsPerCTA = [1, 1], order = [1, 0]}>
#dst = #ttg.blocked<{sizePerThread = [4, 1], threadsPerWarp = [4, 8], warpsPerCTA = [1, 1], order = [0, 1]}>
module attributes {"ttg.num-ctas"=1:i32, "ttg.num-warps"=1:i32, "ttg.threads-per-warp"=32:i32, "ttg.target"="cuda:89"} {
 tt.func private @convert(%v: tensor<16x16xf32, #src>) -> tensor<16x16xf32, #dst> {
  %r = ttg.convert_layout %v : tensor<16x16xf32, #src> -> tensor<16x16xf32, #dst>
  tt.return %r : tensor<16x16xf32, #dst>
 }
}
