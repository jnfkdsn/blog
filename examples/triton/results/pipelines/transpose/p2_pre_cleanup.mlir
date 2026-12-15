#blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [32, 1], warpsPerCTA = [4, 1], order = [1, 0]}>
#blocked1 = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 32], warpsPerCTA = [4, 1], order = [1, 0]}>
#blocked2 = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
#blocked3 = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [32, 1], warpsPerCTA = [4, 1], order = [0, 1]}>
#blocked4 = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 32], warpsPerCTA = [1, 4], order = [0, 1]}>
#blocked5 = #ttg.blocked<{sizePerThread = [4, 1], threadsPerWarp = [8, 4], warpsPerCTA = [1, 4], order = [0, 1]}>
#blocked6 = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [4, 8], warpsPerCTA = [4, 1], order = [1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:89", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @copy_tile(%arg0: !tt.ptr<f32> {tt.divisibility = 16 : i32}, %arg1: !tt.ptr<f32> {tt.divisibility = 16 : i32}, %arg2: i32) {
    %cst = arith.constant dense<32> : tensor<32x1xi32, #blocked>
    %cst_0 = arith.constant dense<32> : tensor<1x32xi32, #blocked1>
    %cst_1 = arith.constant dense<0.000000e+00> : tensor<32x32xf32, #blocked1>
    %0 = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32, #blocked2>
    %1 = ttg.convert_layout %0 : tensor<32xi32, #blocked2> -> tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked3}>>
    %2 = tt.expand_dims %1 {axis = 1 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked3}>> -> tensor<32x1xi32, #blocked3>
    %3 = ttg.convert_layout %2 : tensor<32x1xi32, #blocked3> -> tensor<32x1xi32, #blocked>
    %4 = ttg.convert_layout %0 : tensor<32xi32, #blocked2> -> tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked4}>>
    %5 = tt.expand_dims %4 {axis = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked4}>> -> tensor<1x32xi32, #blocked4>
    %6 = ttg.convert_layout %5 : tensor<1x32xi32, #blocked4> -> tensor<1x32xi32, #blocked1>
    %7 = tt.broadcast %3 : tensor<32x1xi32, #blocked> -> tensor<32x32xi32, #blocked>
    %8 = ttg.convert_layout %7 : tensor<32x32xi32, #blocked> -> tensor<32x32xi32, #blocked1>
    %9 = tt.broadcast %6 : tensor<1x32xi32, #blocked1> -> tensor<32x32xi32, #blocked1>
    %10 = arith.muli %6, %cst_0 : tensor<1x32xi32, #blocked1>
    %11 = tt.broadcast %10 : tensor<1x32xi32, #blocked1> -> tensor<32x32xi32, #blocked1>
    %12 = arith.addi %8, %11 : tensor<32x32xi32, #blocked1>
    %13 = arith.muli %3, %cst : tensor<32x1xi32, #blocked>
    %14 = tt.broadcast %13 : tensor<32x1xi32, #blocked> -> tensor<32x32xi32, #blocked>
    %15 = ttg.convert_layout %14 : tensor<32x32xi32, #blocked> -> tensor<32x32xi32, #blocked1>
    %16 = arith.addi %15, %9 : tensor<32x32xi32, #blocked1>
    %17 = tt.splat %arg0 : !tt.ptr<f32> -> tensor<32x32x!tt.ptr<f32>, #blocked1>
    %18 = tt.splat %arg1 : !tt.ptr<f32> -> tensor<32x32x!tt.ptr<f32>, #blocked1>
    %19 = tt.addptr %17, %12 : tensor<32x32x!tt.ptr<f32>, #blocked1>, tensor<32x32xi32, #blocked1>
    %20 = tt.addptr %18, %16 : tensor<32x32x!tt.ptr<f32>, #blocked1>, tensor<32x32xi32, #blocked1>
    %21 = tt.splat %arg2 : i32 -> tensor<1x32xi32, #blocked1>
    %22 = arith.cmpi slt, %6, %21 : tensor<1x32xi32, #blocked1>
    %23 = tt.broadcast %22 : tensor<1x32xi1, #blocked1> -> tensor<32x32xi1, #blocked1>
    %24 = ttg.convert_layout %19 : tensor<32x32x!tt.ptr<f32>, #blocked1> -> tensor<32x32x!tt.ptr<f32>, #blocked5>
    %25 = ttg.convert_layout %23 : tensor<32x32xi1, #blocked1> -> tensor<32x32xi1, #blocked5>
    %26 = ttg.convert_layout %cst_1 : tensor<32x32xf32, #blocked1> -> tensor<32x32xf32, #blocked5>
    %27 = tt.load %24, %25, %26 : tensor<32x32x!tt.ptr<f32>, #blocked5>
    %28 = ttg.convert_layout %27 : tensor<32x32xf32, #blocked5> -> tensor<32x32xf32, #blocked1>
    %29 = ttg.convert_layout %20 : tensor<32x32x!tt.ptr<f32>, #blocked1> -> tensor<32x32x!tt.ptr<f32>, #blocked6>
    %30 = ttg.convert_layout %28 : tensor<32x32xf32, #blocked1> -> tensor<32x32xf32, #blocked6>
    tt.store %29, %30 : tensor<32x32x!tt.ptr<f32>, #blocked6>
    tt.return
  }
}

