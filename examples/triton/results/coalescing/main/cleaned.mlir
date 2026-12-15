#blocked = #ttg.blocked<{sizePerThread = [4, 1], threadsPerWarp = [8, 4], warpsPerCTA = [1, 4], order = [0, 1]}>
#blocked1 = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [4, 8], warpsPerCTA = [4, 1], order = [1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:89", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @copy_tile(%arg0: !tt.ptr<f32> {tt.divisibility = 16 : i32}, %arg1: !tt.ptr<f32> {tt.divisibility = 16 : i32}, %arg2: i32) {
    %cst = arith.constant dense<0.000000e+00> : tensor<32x32xf32, #blocked>
    %cst_0 = arith.constant dense<32> : tensor<32x32xi32, #blocked>
    %cst_1 = arith.constant dense<32> : tensor<32x32xi32, #blocked1>
    %0 = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked}>>
    %1 = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked1}>>
    %2 = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked}>>
    %3 = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked1}>>
    %4 = tt.expand_dims %0 {axis = 1 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked}>> -> tensor<32x1xi32, #blocked>
    %5 = tt.expand_dims %1 {axis = 1 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked1}>> -> tensor<32x1xi32, #blocked1>
    %6 = tt.expand_dims %2 {axis = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked}>> -> tensor<1x32xi32, #blocked>
    %7 = tt.expand_dims %3 {axis = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked1}>> -> tensor<1x32xi32, #blocked1>
    %8 = tt.broadcast %4 : tensor<32x1xi32, #blocked> -> tensor<32x32xi32, #blocked>
    %9 = tt.broadcast %5 : tensor<32x1xi32, #blocked1> -> tensor<32x32xi32, #blocked1>
    %10 = tt.broadcast %6 : tensor<1x32xi32, #blocked> -> tensor<32x32xi32, #blocked>
    %11 = tt.broadcast %7 : tensor<1x32xi32, #blocked1> -> tensor<32x32xi32, #blocked1>
    %12 = arith.muli %10, %cst_0 : tensor<32x32xi32, #blocked>
    %13 = arith.addi %8, %12 : tensor<32x32xi32, #blocked>
    %14 = arith.muli %9, %cst_1 : tensor<32x32xi32, #blocked1>
    %15 = arith.addi %14, %11 : tensor<32x32xi32, #blocked1>
    %16 = tt.splat %arg0 : !tt.ptr<f32> -> tensor<32x32x!tt.ptr<f32>, #blocked>
    %17 = tt.splat %arg1 : !tt.ptr<f32> -> tensor<32x32x!tt.ptr<f32>, #blocked1>
    %18 = tt.addptr %16, %13 : tensor<32x32x!tt.ptr<f32>, #blocked>, tensor<32x32xi32, #blocked>
    %19 = tt.addptr %17, %15 : tensor<32x32x!tt.ptr<f32>, #blocked1>, tensor<32x32xi32, #blocked1>
    %20 = tt.splat %arg2 : i32 -> tensor<32x32xi32, #blocked>
    %21 = arith.cmpi slt, %10, %20 : tensor<32x32xi32, #blocked>
    %22 = tt.load %18, %21, %cst : tensor<32x32x!tt.ptr<f32>, #blocked>
    %23 = ttg.convert_layout %22 : tensor<32x32xf32, #blocked> -> tensor<32x32xf32, #blocked1>
    tt.store %19, %23 : tensor<32x32x!tt.ptr<f32>, #blocked1>
    tt.return
  }
}

