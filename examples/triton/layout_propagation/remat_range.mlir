#a = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [2], order = [0]}>
#b = #ttg.blocked<{sizePerThread = [2], threadsPerWarp = [32], warpsPerCTA = [2], order = [0]}>
module attributes {"ttg.num-ctas"=1:i32, "ttg.num-warps"=2:i32, "ttg.threads-per-warp"=32:i32, "ttg.target"="cuda:89"} {
 tt.func public @remat_range(%base: i32) -> (tensor<128xi32, #a>, tensor<128xi32, #b>) {
  %i = tt.make_range {start=0:i32,end=128:i32} : tensor<128xi32, #a>
  %base_t = tt.splat %base : i32 -> tensor<128xi32, #a>
  %v = arith.addi %i, %base_t : tensor<128xi32, #a>
  %c = ttg.convert_layout %v : tensor<128xi32, #a> -> tensor<128xi32, #b>
  tt.return %v, %c : tensor<128xi32, #a>, tensor<128xi32, #b>
 }
}
