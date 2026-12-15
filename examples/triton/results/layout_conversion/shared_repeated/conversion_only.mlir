#src = #ttg.blocked<{sizePerThread = [1, 2], threadsPerWarp = [32, 1], warpsPerCTA = [2, 1], order = [1, 0]}>
#dst = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [32, 1], warpsPerCTA = [1, 2], order = [1, 0]}>
module attributes {"ttg.num-ctas"=1:i32, "ttg.num-warps"=2:i32, "ttg.threads-per-warp"=32:i32, "ttg.target"="cuda:89"} {
 tt.func private @convert(%v: tensor<512x2xf32, #src>) -> tensor<512x2xf32, #dst> {
  %r = ttg.convert_layout %v : tensor<512x2xf32, #src> -> tensor<512x2xf32, #dst>
  tt.return %r : tensor<512x2xf32, #dst>
 }
}
