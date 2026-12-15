#a = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [2], order = [0]}>
#b = #ttg.blocked<{sizePerThread = [2], threadsPerWarp = [32], warpsPerCTA = [2], order = [0]}>
module attributes {"ttg.num-ctas"=1:i32, "ttg.num-warps"=2:i32, "ttg.threads-per-warp"=32:i32, "ttg.target"="cuda:89"} {
 tt.func public @extension(%x: tensor<128xf16,#a>) -> tensor<128xf32,#b> {
  %wide = arith.extf %x : tensor<128xf16,#a> to tensor<128xf32,#a>
  %converted = ttg.convert_layout %wide : tensor<128xf32,#a> -> tensor<128xf32,#b>
  tt.return %converted : tensor<128xf32,#b>
 }
}
