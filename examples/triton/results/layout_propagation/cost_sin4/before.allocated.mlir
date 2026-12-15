#blocked = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [2], order = [0]}>
#blocked1 = #ttg.blocked<{sizePerThread = [2], threadsPerWarp = [32], warpsPerCTA = [2], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 2 : i32, ttg.shared = 512 : i32, ttg.target = "cuda:89", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @cost_sin4(%arg0: f32) -> (tensor<128xf32, #blocked>, tensor<128xf32, #blocked1>) {
    %0 = tt.make_range {end = 128 : i32, start = 0 : i32} : tensor<128xi32, #blocked>
    %1 = arith.sitofp %0 : tensor<128xi32, #blocked> to tensor<128xf32, #blocked>
    %2 = tt.splat %arg0 : f32 -> tensor<128xf32, #blocked>
    %3 = arith.addf %1, %2 : tensor<128xf32, #blocked>
    %4 = math.sin %3 : tensor<128xf32, #blocked>
    %5 = math.sin %4 : tensor<128xf32, #blocked>
    %6 = math.sin %5 : tensor<128xf32, #blocked>
    %7 = math.sin %6 : tensor<128xf32, #blocked>
    %8 = ttg.convert_layout %7 {allocation.offset = 0 : i32} : tensor<128xf32, #blocked> -> tensor<128xf32, #blocked1>
    tt.return %7, %8 : tensor<128xf32, #blocked>, tensor<128xf32, #blocked1>
  }
}

