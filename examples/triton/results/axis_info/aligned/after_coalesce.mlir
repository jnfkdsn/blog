#blocked = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [1], order = [0]}>
#blocked1 = #ttg.blocked<{sizePerThread = [4], threadsPerWarp = [32], warpsPerCTA = [1], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, ttg.target = "cuda:89", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @copy(%arg0: !tt.ptr<f32> {tt.divisibility = 16 : i32}, %arg1: !tt.ptr<f32> {tt.divisibility = 16 : i32}, %arg2: i32 {tt.divisibility = 16 : i32}) {
    %0 = tt.get_program_id x : i32
    %c128_i32 = arith.constant 128 : i32
    %1 = arith.muli %0, %c128_i32 : i32
    %2 = tt.splat %1 : i32 -> tensor<128xi32, #blocked>
    %3 = tt.make_range {end = 128 : i32, start = 0 : i32} : tensor<128xi32, #blocked>
    %4 = arith.addi %2, %3 : tensor<128xi32, #blocked>
    %cst = arith.constant dense<0> : tensor<128xi32, #blocked>
    %5 = arith.addi %4, %cst : tensor<128xi32, #blocked>
    %6 = tt.splat %arg0 : !tt.ptr<f32> -> tensor<128x!tt.ptr<f32>, #blocked>
    %7 = tt.splat %arg1 : !tt.ptr<f32> -> tensor<128x!tt.ptr<f32>, #blocked>
    %8 = tt.addptr %6, %5 : tensor<128x!tt.ptr<f32>, #blocked>, tensor<128xi32, #blocked>
    %9 = tt.addptr %7, %5 : tensor<128x!tt.ptr<f32>, #blocked>, tensor<128xi32, #blocked>
    %10 = tt.splat %arg2 : i32 -> tensor<128xi32, #blocked>
    %11 = arith.cmpi slt, %4, %10 : tensor<128xi32, #blocked>
    %cst_0 = arith.constant dense<0.000000e+00> : tensor<128xf32, #blocked>
    %12 = ttg.convert_layout %8 : tensor<128x!tt.ptr<f32>, #blocked> -> tensor<128x!tt.ptr<f32>, #blocked1>
    %13 = ttg.convert_layout %11 : tensor<128xi1, #blocked> -> tensor<128xi1, #blocked1>
    %14 = ttg.convert_layout %cst_0 : tensor<128xf32, #blocked> -> tensor<128xf32, #blocked1>
    %15 = tt.load %12, %13, %14 : tensor<128x!tt.ptr<f32>, #blocked1>
    %16 = ttg.convert_layout %15 : tensor<128xf32, #blocked1> -> tensor<128xf32, #blocked>
    %17 = ttg.convert_layout %9 : tensor<128x!tt.ptr<f32>, #blocked> -> tensor<128x!tt.ptr<f32>, #blocked1>
    %18 = ttg.convert_layout %16 : tensor<128xf32, #blocked> -> tensor<128xf32, #blocked1>
    %19 = ttg.convert_layout %11 : tensor<128xi1, #blocked> -> tensor<128xi1, #blocked1>
    tt.store %17, %18, %19 : tensor<128x!tt.ptr<f32>, #blocked1>
    tt.return
  }
}

