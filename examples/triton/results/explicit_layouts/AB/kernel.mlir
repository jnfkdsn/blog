#blocked = #ttg.blocked<{sizePerThread = [4], threadsPerWarp = [32], warpsPerCTA = [1], order = [0]}>
#blocked1 = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [1], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, ttg.target = "cuda:89", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @copy(%arg0: !tt.ptr<f32> {tt.divisibility = 16 : i32}, %arg1: !tt.ptr<f32> {tt.divisibility = 16 : i32}, %arg2: i32) attributes {noinline = false} {
    %c128_i32 = arith.constant 128 : i32
    %cst = arith.constant dense<0.000000e+00> : tensor<128xf32, #blocked>
    %0 = tt.get_program_id x : i32
    %1 = arith.muli %0, %c128_i32 : i32
    %2 = tt.make_range {end = 128 : i32, start = 0 : i32} : tensor<128xi32, #blocked>
    %3 = tt.splat %1 : i32 -> tensor<128xi32, #blocked>
    %4 = arith.addi %3, %2 : tensor<128xi32, #blocked>
    %5 = tt.splat %arg0 : !tt.ptr<f32> -> tensor<128x!tt.ptr<f32>, #blocked>
    %6 = tt.addptr %5, %4 : tensor<128x!tt.ptr<f32>, #blocked>, tensor<128xi32, #blocked>
    %7 = tt.splat %arg2 : i32 -> tensor<128xi32, #blocked>
    %8 = arith.cmpi slt, %4, %7 : tensor<128xi32, #blocked>
    %9 = tt.load %6, %8, %cst : tensor<128x!tt.ptr<f32>, #blocked>
    %10 = ttg.convert_layout %9 : tensor<128xf32, #blocked> -> tensor<128xf32, #blocked1>
    %11 = tt.make_range {end = 128 : i32, start = 0 : i32} : tensor<128xi32, #blocked1>
    %12 = tt.splat %1 : i32 -> tensor<128xi32, #blocked1>
    %13 = arith.addi %12, %11 : tensor<128xi32, #blocked1>
    %14 = tt.splat %arg1 : !tt.ptr<f32> -> tensor<128x!tt.ptr<f32>, #blocked1>
    %15 = tt.addptr %14, %13 : tensor<128x!tt.ptr<f32>, #blocked1>, tensor<128xi32, #blocked1>
    %16 = tt.splat %arg2 : i32 -> tensor<128xi32, #blocked1>
    %17 = arith.cmpi slt, %13, %16 : tensor<128xi32, #blocked1>
    tt.store %15, %10, %17 : tensor<128x!tt.ptr<f32>, #blocked1>
    tt.return
  }
}

