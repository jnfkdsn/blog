#blocked = #ttg.blocked<{sizePerThread = [2, 2], threadsPerWarp = [2, 16], warpsPerCTA = [4, 1], order = [1, 0]}>
#blocked1 = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 32], warpsPerCTA = [4, 1], order = [1, 0]}>
#mma = #ttg.nvidia_mma<{versionMajor = 2, versionMinor = 0, warpsPerCTA = [2, 2], instrShape = [16, 8]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:89", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @matmul(%arg0: !tt.ptr<f16>, %arg1: !tt.ptr<f16>, %arg2: !tt.ptr<f32>, %arg3: !tt.ptr<f32>, %arg4: i32, %arg5: i32, %arg6: i32) attributes {noinline = false} {
    %cst = arith.constant dense<0.000000e+00> : tensor<32x32xf32, #blocked>
    %cst_0 = arith.constant dense<0.000000e+00> : tensor<32x32xf16, #blocked1>
    %cst_1 = arith.constant dense<32> : tensor<32x1xi32, #blocked1>
    %0 = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked1}>>
    %1 = tt.expand_dims %0 {axis = 1 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked1}>> -> tensor<32x1xi32, #blocked1>
    %2 = arith.muli %1, %cst_1 : tensor<32x1xi32, #blocked1>
    %3 = tt.splat %arg0 : !tt.ptr<f16> -> tensor<32x1x!tt.ptr<f16>, #blocked1>
    %4 = tt.addptr %3, %2 : tensor<32x1x!tt.ptr<f16>, #blocked1>, tensor<32x1xi32, #blocked1>
    %5 = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked1}>>
    %6 = tt.expand_dims %5 {axis = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked1}>> -> tensor<1x32xi32, #blocked1>
    %7 = tt.broadcast %4 : tensor<32x1x!tt.ptr<f16>, #blocked1> -> tensor<32x32x!tt.ptr<f16>, #blocked1>
    %8 = tt.broadcast %6 : tensor<1x32xi32, #blocked1> -> tensor<32x32xi32, #blocked1>
    %9 = tt.addptr %7, %8 : tensor<32x32x!tt.ptr<f16>, #blocked1>, tensor<32x32xi32, #blocked1>
    %10 = tt.splat %arg4 : i32 -> tensor<32x1xi32, #blocked1>
    %11 = arith.cmpi slt, %1, %10 : tensor<32x1xi32, #blocked1>
    %12 = tt.splat %arg6 : i32 -> tensor<1x32xi32, #blocked1>
    %13 = arith.cmpi slt, %6, %12 : tensor<1x32xi32, #blocked1>
    %14 = tt.broadcast %11 : tensor<32x1xi1, #blocked1> -> tensor<32x32xi1, #blocked1>
    %15 = tt.broadcast %13 : tensor<1x32xi1, #blocked1> -> tensor<32x32xi1, #blocked1>
    %16 = arith.andi %14, %15 : tensor<32x32xi1, #blocked1>
    %17 = tt.load %9, %16, %cst_0 : tensor<32x32x!tt.ptr<f16>, #blocked1>
    %18 = tt.splat %arg1 : !tt.ptr<f16> -> tensor<32x1x!tt.ptr<f16>, #blocked1>
    %19 = tt.addptr %18, %2 : tensor<32x1x!tt.ptr<f16>, #blocked1>, tensor<32x1xi32, #blocked1>
    %20 = tt.broadcast %19 : tensor<32x1x!tt.ptr<f16>, #blocked1> -> tensor<32x32x!tt.ptr<f16>, #blocked1>
    %21 = tt.addptr %20, %8 : tensor<32x32x!tt.ptr<f16>, #blocked1>, tensor<32x32xi32, #blocked1>
    %22 = tt.splat %arg6 : i32 -> tensor<32x1xi32, #blocked1>
    %23 = arith.cmpi slt, %1, %22 : tensor<32x1xi32, #blocked1>
    %24 = tt.splat %arg5 : i32 -> tensor<1x32xi32, #blocked1>
    %25 = arith.cmpi slt, %6, %24 : tensor<1x32xi32, #blocked1>
    %26 = tt.broadcast %23 : tensor<32x1xi1, #blocked1> -> tensor<32x32xi1, #blocked1>
    %27 = tt.broadcast %25 : tensor<1x32xi1, #blocked1> -> tensor<32x32xi1, #blocked1>
    %28 = arith.andi %26, %27 : tensor<32x32xi1, #blocked1>
    %29 = tt.load %21, %28, %cst_0 : tensor<32x32x!tt.ptr<f16>, #blocked1>
    %30 = ttg.convert_layout %17 : tensor<32x32xf16, #blocked1> -> tensor<32x32xf16, #ttg.dot_op<{opIdx = 0, parent = #blocked}>>
    %31 = ttg.convert_layout %29 : tensor<32x32xf16, #blocked1> -> tensor<32x32xf16, #ttg.dot_op<{opIdx = 1, parent = #blocked}>>
    %32 = ttg.convert_layout %cst : tensor<32x32xf32, #blocked> -> tensor<32x32xf32, #mma>
    %33 = ttg.convert_layout %30 : tensor<32x32xf16, #ttg.dot_op<{opIdx = 0, parent = #blocked}>> -> tensor<32x32xf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 2}>>
    %34 = ttg.convert_layout %31 : tensor<32x32xf16, #ttg.dot_op<{opIdx = 1, parent = #blocked}>> -> tensor<32x32xf16, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 2}>>
    %35 = tt.dot %33, %34, %32 : tensor<32x32xf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 2}>> * tensor<32x32xf16, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 2}>> -> tensor<32x32xf32, #mma>
    %36 = ttg.convert_layout %35 : tensor<32x32xf32, #mma> -> tensor<32x32xf32, #blocked>
    %37 = tt.splat %arg3 : !tt.ptr<f32> -> tensor<32x1x!tt.ptr<f32>, #blocked1>
    %38 = tt.addptr %37, %2 : tensor<32x1x!tt.ptr<f32>, #blocked1>, tensor<32x1xi32, #blocked1>
    %39 = tt.broadcast %38 : tensor<32x1x!tt.ptr<f32>, #blocked1> -> tensor<32x32x!tt.ptr<f32>, #blocked1>
    %40 = tt.addptr %39, %8 : tensor<32x32x!tt.ptr<f32>, #blocked1>, tensor<32x32xi32, #blocked1>
    %41 = arith.andi %14, %27 : tensor<32x32xi1, #blocked1>
    %42 = ttg.convert_layout %36 : tensor<32x32xf32, #blocked> -> tensor<32x32xf32, #blocked1>
    tt.store %40, %42, %41 : tensor<32x32x!tt.ptr<f32>, #blocked1>
    tt.return
  }
}

