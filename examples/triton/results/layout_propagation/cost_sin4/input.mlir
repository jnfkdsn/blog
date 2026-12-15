#a = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [2], order = [0]}>
#b = #ttg.blocked<{sizePerThread = [2], threadsPerWarp = [32], warpsPerCTA = [2], order = [0]}>
module attributes {"ttg.num-ctas"=1:i32, "ttg.num-warps"=2:i32, "ttg.threads-per-warp"=32:i32, "ttg.target"="cuda:89"} {
 tt.func public @cost_sin4(%base: f32) -> (tensor<128xf32, #a>, tensor<128xf32, #b>) {
  %i = tt.make_range {start=0:i32,end=128:i32} : tensor<128xi32, #a>
  %f = arith.sitofp %i : tensor<128xi32, #a> to tensor<128xf32, #a>
  %base_t = tt.splat %base : f32 -> tensor<128xf32, #a>
  %v = arith.addf %f, %base_t : tensor<128xf32, #a>
  %s0 = math.sin %v : tensor<128xf32, #a>
  %s1 = math.sin %s0 : tensor<128xf32, #a>
  %s2 = math.sin %s1 : tensor<128xf32, #a>
  %s3 = math.sin %s2 : tensor<128xf32, #a>
  %c = ttg.convert_layout %s3 : tensor<128xf32, #a> -> tensor<128xf32, #b>
  tt.return %s3, %c : tensor<128xf32, #a>, tensor<128xf32, #b>
 }
}
