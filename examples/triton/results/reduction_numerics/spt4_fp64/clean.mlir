#blocked = #ttg.blocked<{sizePerThread = [4], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:89", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @sum_values(%arg0: !tt.ptr<f32>, %arg1: !tt.ptr<f64>, %arg2: i32) attributes {noinline = false} {
    %cst = arith.constant dense<0.000000e+00> : tensor<128xf32, #blocked>
    %0 = tt.make_range {end = 128 : i32, start = 0 : i32} : tensor<128xi32, #blocked>
    %1 = tt.splat %arg0 : !tt.ptr<f32> -> tensor<128x!tt.ptr<f32>, #blocked>
    %2 = tt.addptr %1, %0 : tensor<128x!tt.ptr<f32>, #blocked>, tensor<128xi32, #blocked>
    %3 = tt.splat %arg2 : i32 -> tensor<128xi32, #blocked>
    %4 = arith.cmpi slt, %0, %3 : tensor<128xi32, #blocked>
    %5 = tt.load %2, %4, %cst : tensor<128x!tt.ptr<f32>, #blocked>
    %6 = arith.extf %5 : tensor<128xf32, #blocked> to tensor<128xf64, #blocked>
    %7 = "tt.reduce"(%6) <{axis = 0 : i32}> ({
    ^bb0(%arg3: f64, %arg4: f64):
      %8 = arith.addf %arg3, %arg4 : f64
      tt.reduce.return %8 : f64
    }) : (tensor<128xf64, #blocked>) -> f64
    tt.store %arg1, %7 : !tt.ptr<f64>
    tt.return
  }
}
