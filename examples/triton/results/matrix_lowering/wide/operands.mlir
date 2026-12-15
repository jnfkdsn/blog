#blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 32], warpsPerCTA = [2, 2], order = [1, 0]}>
#blocked1 = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 32], warpsPerCTA = [4, 1], order = [1, 0]}>
#mma = #ttg.nvidia_mma<{versionMajor = 2, versionMinor = 0, warpsPerCTA = [1, 4], instrShape = [16, 8]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:89", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @matmul(%arg0: !tt.ptr<f16>, %arg1: !tt.ptr<f16>, %arg2: !tt.ptr<f32>, %arg3: !tt.ptr<f32>, %arg4: i32, %arg5: i32, %arg6: i32) attributes {noinline = false} {
    %cst = arith.constant dense<0.000000e+00> : tensor<32x64xf32, #mma>
    %cst_0 = arith.constant dense<0.000000e+00> : tensor<32x64xf16, #blocked>
    %cst_1 = arith.constant dense<0.000000e+00> : tensor<32x32xf16, #blocked1>
    %cst_2 = arith.constant dense<64> : tensor<32x1xi32, #blocked>
    %cst_3 = arith.constant dense<32> : tensor<32x1xi32, #blocked1>
    %0 = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked1}>>
    %1 = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked}>>
    %2 = tt.expand_dims %0 {axis = 1 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked1}>> -> tensor<32x1xi32, #blocked1>
    %3 = tt.expand_dims %1 {axis = 1 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked}>> -> tensor<32x1xi32, #blocked>
    %4 = arith.muli %2, %cst_3 : tensor<32x1xi32, #blocked1>
    %5 = tt.splat %arg0 : !tt.ptr<f16> -> tensor<32x1x!tt.ptr<f16>, #blocked1>
    %6 = tt.addptr %5, %4 : tensor<32x1x!tt.ptr<f16>, #blocked1>, tensor<32x1xi32, #blocked1>
    %7 = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked1}>>
    %8 = tt.expand_dims %7 {axis = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked1}>> -> tensor<1x32xi32, #blocked1>
    %9 = tt.broadcast %6 : tensor<32x1x!tt.ptr<f16>, #blocked1> -> tensor<32x32x!tt.ptr<f16>, #blocked1>
    %10 = tt.broadcast %8 : tensor<1x32xi32, #blocked1> -> tensor<32x32xi32, #blocked1>
    %11 = tt.addptr %9, %10 : tensor<32x32x!tt.ptr<f16>, #blocked1>, tensor<32x32xi32, #blocked1>
    %12 = tt.splat %arg4 : i32 -> tensor<32x1xi32, #blocked1>
    %13 = tt.splat %arg4 : i32 -> tensor<32x1xi32, #blocked>
    %14 = arith.cmpi slt, %2, %12 : tensor<32x1xi32, #blocked1>
    %15 = arith.cmpi slt, %3, %13 : tensor<32x1xi32, #blocked>
    %16 = tt.splat %arg6 : i32 -> tensor<1x32xi32, #blocked1>
    %17 = arith.cmpi slt, %8, %16 : tensor<1x32xi32, #blocked1>
    %18 = tt.broadcast %14 : tensor<32x1xi1, #blocked1> -> tensor<32x32xi1, #blocked1>
    %19 = tt.broadcast %17 : tensor<1x32xi1, #blocked1> -> tensor<32x32xi1, #blocked1>
    %20 = arith.andi %18, %19 : tensor<32x32xi1, #blocked1>
    %21 = tt.load %11, %20, %cst_1 : tensor<32x32x!tt.ptr<f16>, #blocked1>
    %22 = arith.muli %3, %cst_2 : tensor<32x1xi32, #blocked>
    %23 = tt.splat %arg1 : !tt.ptr<f16> -> tensor<32x1x!tt.ptr<f16>, #blocked>
    %24 = tt.addptr %23, %22 : tensor<32x1x!tt.ptr<f16>, #blocked>, tensor<32x1xi32, #blocked>
    %25 = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 0, parent = #blocked}>>
    %26 = tt.expand_dims %25 {axis = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 0, parent = #blocked}>> -> tensor<1x64xi32, #blocked>
    %27 = tt.broadcast %24 : tensor<32x1x!tt.ptr<f16>, #blocked> -> tensor<32x64x!tt.ptr<f16>, #blocked>
    %28 = tt.broadcast %26 : tensor<1x64xi32, #blocked> -> tensor<32x64xi32, #blocked>
    %29 = tt.addptr %27, %28 : tensor<32x64x!tt.ptr<f16>, #blocked>, tensor<32x64xi32, #blocked>
    %30 = tt.splat %arg6 : i32 -> tensor<32x1xi32, #blocked>
    %31 = arith.cmpi slt, %3, %30 : tensor<32x1xi32, #blocked>
    %32 = tt.splat %arg5 : i32 -> tensor<1x64xi32, #blocked>
    %33 = arith.cmpi slt, %26, %32 : tensor<1x64xi32, #blocked>
    %34 = tt.broadcast %31 : tensor<32x1xi1, #blocked> -> tensor<32x64xi1, #blocked>
    %35 = tt.broadcast %33 : tensor<1x64xi1, #blocked> -> tensor<32x64xi1, #blocked>
    %36 = arith.andi %34, %35 : tensor<32x64xi1, #blocked>
    %37 = tt.load %29, %36, %cst_0 : tensor<32x64x!tt.ptr<f16>, #blocked>
    %38 = ttg.convert_layout %21 : tensor<32x32xf16, #blocked1> -> tensor<32x32xf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 2}>>
    %39 = ttg.convert_layout %37 : tensor<32x64xf16, #blocked> -> tensor<32x64xf16, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 2}>>
    %40 = tt.dot %38, %39, %cst : tensor<32x32xf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 2}>> * tensor<32x64xf16, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 2}>> -> tensor<32x64xf32, #mma>
    %41 = tt.splat %arg3 : !tt.ptr<f32> -> tensor<32x1x!tt.ptr<f32>, #blocked>
    %42 = tt.addptr %41, %22 : tensor<32x1x!tt.ptr<f32>, #blocked>, tensor<32x1xi32, #blocked>
    %43 = tt.broadcast %42 : tensor<32x1x!tt.ptr<f32>, #blocked> -> tensor<32x64x!tt.ptr<f32>, #blocked>
    %44 = tt.addptr %43, %28 : tensor<32x64x!tt.ptr<f32>, #blocked>, tensor<32x64xi32, #blocked>
    %45 = tt.broadcast %15 : tensor<32x1xi1, #blocked> -> tensor<32x64xi1, #blocked>
    %46 = arith.andi %45, %35 : tensor<32x64xi1, #blocked>
    %47 = ttg.convert_layout %40 : tensor<32x64xf32, #mma> -> tensor<32x64xf32, #blocked>
    tt.store %44, %47, %46 : tensor<32x64x!tt.ptr<f32>, #blocked>
    tt.return
  }
}

