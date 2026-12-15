#blocked = #ttg.blocked<{sizePerThread = [1, 2], threadsPerWarp = [32, 1], warpsPerCTA = [1, 1], order = [1, 0]}>
#blocked1 = #ttg.blocked<{sizePerThread = [2, 1], threadsPerWarp = [16, 2], warpsPerCTA = [1, 1], order = [1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, ttg.shared = 0 : i32, ttg.target = "cuda:89", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @boundary(%arg0: !tt.ptr<f32> {tt.divisibility = 16 : i32}, %arg1: !tt.ptr<f32> {tt.divisibility = 16 : i32}) {
    %0 = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked}>>
    %1 = tt.make_range {end = 2 : i32, start = 0 : i32} : tensor<2xi32, #ttg.slice<{dim = 0, parent = #blocked}>>
    %2 = tt.expand_dims %0 {axis = 1 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked}>> -> tensor<32x1xi32, #blocked>
    %3 = tt.expand_dims %1 {axis = 0 : i32} : tensor<2xi32, #ttg.slice<{dim = 0, parent = #blocked}>> -> tensor<1x2xi32, #blocked>
    %4 = tt.broadcast %2 : tensor<32x1xi32, #blocked> -> tensor<32x2xi32, #blocked>
    %5 = tt.broadcast %3 : tensor<1x2xi32, #blocked> -> tensor<32x2xi32, #blocked>
    %cst = arith.constant dense<2> : tensor<32x2xi32, #blocked>
    %6 = arith.muli %4, %cst : tensor<32x2xi32, #blocked>
    %7 = arith.addi %6, %5 : tensor<32x2xi32, #blocked>
    %8 = tt.splat %arg0 : !tt.ptr<f32> -> tensor<32x2x!tt.ptr<f32>, #blocked>
    %9 = tt.addptr %8, %7 : tensor<32x2x!tt.ptr<f32>, #blocked>, tensor<32x2xi32, #blocked>
    %10 = tt.load %9 : tensor<32x2x!tt.ptr<f32>, #blocked>
    %11 = ttg.convert_layout %10 : tensor<32x2xf32, #blocked> -> tensor<32x2xf32, #blocked1>
    %cst_0 = arith.constant dense<1.000000e+00> : tensor<32x2xf32, #blocked1>
    %12 = arith.addf %11, %cst_0 : tensor<32x2xf32, #blocked1>
    %13 = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked1}>>
    %14 = tt.make_range {end = 2 : i32, start = 0 : i32} : tensor<2xi32, #ttg.slice<{dim = 0, parent = #blocked1}>>
    %15 = tt.expand_dims %13 {axis = 1 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked1}>> -> tensor<32x1xi32, #blocked1>
    %16 = tt.expand_dims %14 {axis = 0 : i32} : tensor<2xi32, #ttg.slice<{dim = 0, parent = #blocked1}>> -> tensor<1x2xi32, #blocked1>
    %17 = tt.broadcast %15 : tensor<32x1xi32, #blocked1> -> tensor<32x2xi32, #blocked1>
    %18 = tt.broadcast %16 : tensor<1x2xi32, #blocked1> -> tensor<32x2xi32, #blocked1>
    %cst_1 = arith.constant dense<2> : tensor<32x2xi32, #blocked1>
    %19 = arith.muli %17, %cst_1 : tensor<32x2xi32, #blocked1>
    %20 = arith.addi %19, %18 : tensor<32x2xi32, #blocked1>
    %21 = tt.splat %arg1 : !tt.ptr<f32> -> tensor<32x2x!tt.ptr<f32>, #blocked1>
    %22 = tt.addptr %21, %20 : tensor<32x2x!tt.ptr<f32>, #blocked1>, tensor<32x2xi32, #blocked1>
    tt.store %22, %12 : tensor<32x2x!tt.ptr<f32>, #blocked1>
    tt.return
  }
}

