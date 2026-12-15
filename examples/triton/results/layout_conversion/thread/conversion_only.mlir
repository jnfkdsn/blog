#src = #ttg.blocked<{sizePerThread = [2, 2], threadsPerWarp = [1, 32], warpsPerCTA = [1, 1], order = [1, 0]}>
#dst = #ttg.blocked<{sizePerThread = [2, 2], threadsPerWarp = [1, 32], warpsPerCTA = [1, 1], order = [0, 1]}>
module attributes {"ttg.num-ctas"=1:i32, "ttg.num-warps"=1:i32, "ttg.threads-per-warp"=32:i32, "ttg.target"="cuda:89"} {
 tt.func private @convert(%v: tensor<2x64xf32, #src>) -> tensor<2x64xf32, #dst> {
  %r = ttg.convert_layout %v : tensor<2x64xf32, #src> -> tensor<2x64xf32, #dst>
  tt.return %r : tensor<2x64xf32, #dst>
 }
}
