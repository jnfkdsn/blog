#blocked = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [2], order = [0]}>
#blocked1 = #ttg.blocked<{sizePerThread = [2], threadsPerWarp = [32], warpsPerCTA = [2], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 2 : i32, ttg.shared = 0 : i32, ttg.target = "cuda:89", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @cost_sin3(%arg0: f32) -> (tensor<128xf32, #blocked>, tensor<128xf32, #blocked1>) {
    %0 = tt.make_range {end = 128 : i32, start = 0 : i32} : tensor<128xi32, #blocked1>
    %1 = tt.make_range {end = 128 : i32, start = 0 : i32} : tensor<128xi32, #blocked>
    %2 = arith.sitofp %0 : tensor<128xi32, #blocked1> to tensor<128xf32, #blocked1>
    %3 = arith.sitofp %1 : tensor<128xi32, #blocked> to tensor<128xf32, #blocked>
    %4 = tt.splat %arg0 : f32 -> tensor<128xf32, #blocked1>
    %5 = tt.splat %arg0 : f32 -> tensor<128xf32, #blocked>
    %6 = arith.addf %2, %4 : tensor<128xf32, #blocked1>
    %7 = arith.addf %3, %5 : tensor<128xf32, #blocked>
    %8 = math.sin %6 : tensor<128xf32, #blocked1>
    %9 = math.sin %7 : tensor<128xf32, #blocked>
    %10 = math.sin %8 : tensor<128xf32, #blocked1>
    %11 = math.sin %9 : tensor<128xf32, #blocked>
    %12 = math.sin %10 : tensor<128xf32, #blocked1>
    %13 = math.sin %11 : tensor<128xf32, #blocked>
    tt.return %13, %12 : tensor<128xf32, #blocked>, tensor<128xf32, #blocked1>
  }
}

