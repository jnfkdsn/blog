#a = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [2], order = [0]}>
#b = #ttg.blocked<{sizePerThread = [2], threadsPerWarp = [32], warpsPerCTA = [2], order = [0]}>
module attributes {"ttg.num-ctas"=1:i32, "ttg.num-warps"=2:i32, "ttg.threads-per-warp"=32:i32, "ttg.target"="cuda:89"} {
 tt.func public @conflict(%x: tensor<128xf32,#a>, %y: tensor<128xf32,#b>) -> tensor<128xf32,#a> {
  %yb = ttg.convert_layout %y : tensor<128xf32,#b> -> tensor<128xf32,#a>
  %sum = arith.addf %x, %yb : tensor<128xf32,#a>
  tt.return %sum : tensor<128xf32,#a>
 }
}
