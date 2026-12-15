#blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [32, 1], warpsPerCTA = [4, 1], order = [1, 0]}>
#blocked1 = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [2, 16], warpsPerCTA = [4, 1], order = [1, 0]}>
#blocked2 = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
#blocked3 = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [32, 1], warpsPerCTA = [4, 1], order = [0, 1]}>
#blocked4 = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 32], warpsPerCTA = [1, 4], order = [0, 1]}>
#blocked5 = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 32], warpsPerCTA = [4, 1], order = [1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:89", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @dot(%arg0: !tt.ptr<f8E4M3FN>, %arg1: !tt.ptr<f8E4M3FN>, %arg2: !tt.ptr<f32>) attributes {noinline = false} {
    %cst = arith.constant dense<16> : tensor<16x1xi32, #blocked>
    %cst_0 = arith.constant dense<0.000000e+00> : tensor<16x16xf32, #blocked1>
    %cst_1 = arith.constant dense<16> : tensor<32x1xi32, #blocked>
    %cst_2 = arith.constant dense<32> : tensor<16x1xi32, #blocked>
    %0 = tt.make_range {end = 16 : i32, start = 0 : i32} : tensor<16xi32, #blocked2>
    %1 = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32, #blocked2>
    %2 = ttg.convert_layout %0 : tensor<16xi32, #blocked2> -> tensor<16xi32, #ttg.slice<{dim = 1, parent = #blocked3}>>
    %3 = tt.expand_dims %2 {axis = 1 : i32} : tensor<16xi32, #ttg.slice<{dim = 1, parent = #blocked3}>> -> tensor<16x1xi32, #blocked3>
    %4 = ttg.convert_layout %3 : tensor<16x1xi32, #blocked3> -> tensor<16x1xi32, #blocked>
    %5 = arith.muli %4, %cst_2 : tensor<16x1xi32, #blocked>
    %6 = tt.splat %arg0 : !tt.ptr<f8E4M3FN> -> tensor<16x1x!tt.ptr<f8E4M3FN>, #blocked>
    %7 = tt.addptr %6, %5 : tensor<16x1x!tt.ptr<f8E4M3FN>, #blocked>, tensor<16x1xi32, #blocked>
    %8 = ttg.convert_layout %1 : tensor<32xi32, #blocked2> -> tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked4}>>
    %9 = tt.expand_dims %8 {axis = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked4}>> -> tensor<1x32xi32, #blocked4>
    %10 = ttg.convert_layout %9 : tensor<1x32xi32, #blocked4> -> tensor<1x32xi32, #blocked5>
    %11 = tt.broadcast %7 : tensor<16x1x!tt.ptr<f8E4M3FN>, #blocked> -> tensor<16x32x!tt.ptr<f8E4M3FN>, #blocked>
    %12 = ttg.convert_layout %11 : tensor<16x32x!tt.ptr<f8E4M3FN>, #blocked> -> tensor<16x32x!tt.ptr<f8E4M3FN>, #blocked5>
    %13 = tt.broadcast %10 : tensor<1x32xi32, #blocked5> -> tensor<16x32xi32, #blocked5>
    %14 = tt.addptr %12, %13 : tensor<16x32x!tt.ptr<f8E4M3FN>, #blocked5>, tensor<16x32xi32, #blocked5>
    %15 = tt.load %14 : tensor<16x32x!tt.ptr<f8E4M3FN>, #blocked5>
    %16 = ttg.convert_layout %1 : tensor<32xi32, #blocked2> -> tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked3}>>
    %17 = tt.expand_dims %16 {axis = 1 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked3}>> -> tensor<32x1xi32, #blocked3>
    %18 = ttg.convert_layout %17 : tensor<32x1xi32, #blocked3> -> tensor<32x1xi32, #blocked>
    %19 = arith.muli %18, %cst_1 : tensor<32x1xi32, #blocked>
    %20 = tt.splat %arg1 : !tt.ptr<f8E4M3FN> -> tensor<32x1x!tt.ptr<f8E4M3FN>, #blocked>
    %21 = tt.addptr %20, %19 : tensor<32x1x!tt.ptr<f8E4M3FN>, #blocked>, tensor<32x1xi32, #blocked>
    %22 = ttg.convert_layout %0 : tensor<16xi32, #blocked2> -> tensor<16xi32, #ttg.slice<{dim = 0, parent = #blocked4}>>
    %23 = tt.expand_dims %22 {axis = 0 : i32} : tensor<16xi32, #ttg.slice<{dim = 0, parent = #blocked4}>> -> tensor<1x16xi32, #blocked4>
    %24 = ttg.convert_layout %23 : tensor<1x16xi32, #blocked4> -> tensor<1x16xi32, #blocked1>
    %25 = tt.broadcast %21 : tensor<32x1x!tt.ptr<f8E4M3FN>, #blocked> -> tensor<32x16x!tt.ptr<f8E4M3FN>, #blocked>
    %26 = ttg.convert_layout %25 : tensor<32x16x!tt.ptr<f8E4M3FN>, #blocked> -> tensor<32x16x!tt.ptr<f8E4M3FN>, #blocked1>
    %27 = tt.broadcast %24 : tensor<1x16xi32, #blocked1> -> tensor<32x16xi32, #blocked1>
    %28 = tt.addptr %26, %27 : tensor<32x16x!tt.ptr<f8E4M3FN>, #blocked1>, tensor<32x16xi32, #blocked1>
    %29 = tt.load %28 : tensor<32x16x!tt.ptr<f8E4M3FN>, #blocked1>
    %30 = ttg.convert_layout %15 : tensor<16x32xf8E4M3FN, #blocked5> -> tensor<16x32xf8E4M3FN, #ttg.dot_op<{opIdx = 0, parent = #blocked1}>>
    %31 = ttg.convert_layout %29 : tensor<32x16xf8E4M3FN, #blocked1> -> tensor<32x16xf8E4M3FN, #ttg.dot_op<{opIdx = 1, parent = #blocked1}>>
    %32 = ttg.convert_layout %cst_0 : tensor<16x16xf32, #blocked1> -> tensor<16x16xf32, #blocked1>
    %33 = tt.dot %30, %31, %32 : tensor<16x32xf8E4M3FN, #ttg.dot_op<{opIdx = 0, parent = #blocked1}>> * tensor<32x16xf8E4M3FN, #ttg.dot_op<{opIdx = 1, parent = #blocked1}>> -> tensor<16x16xf32, #blocked1>
    %34 = arith.muli %4, %cst : tensor<16x1xi32, #blocked>
    %35 = tt.splat %arg2 : !tt.ptr<f32> -> tensor<16x1x!tt.ptr<f32>, #blocked>
    %36 = tt.addptr %35, %34 : tensor<16x1x!tt.ptr<f32>, #blocked>, tensor<16x1xi32, #blocked>
    %37 = tt.broadcast %36 : tensor<16x1x!tt.ptr<f32>, #blocked> -> tensor<16x16x!tt.ptr<f32>, #blocked>
    %38 = ttg.convert_layout %37 : tensor<16x16x!tt.ptr<f32>, #blocked> -> tensor<16x16x!tt.ptr<f32>, #blocked1>
    %39 = tt.broadcast %24 : tensor<1x16xi32, #blocked1> -> tensor<16x16xi32, #blocked1>
    %40 = tt.addptr %38, %39 : tensor<16x16x!tt.ptr<f32>, #blocked1>, tensor<16x16xi32, #blocked1>
    tt.store %40, %33 : tensor<16x16x!tt.ptr<f32>, #blocked1>
    tt.return
  }
}

