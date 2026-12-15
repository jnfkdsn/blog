#blocked = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [4, 8], warpsPerCTA = [1, 1], order = [1, 0]}>
#mma = #ttg.nvidia_mma<{versionMajor = 2, versionMinor = 0, warpsPerCTA = [1, 1], instrShape = [16, 8]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, ttg.target = "cuda:89", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @matrix(%arg0: !tt.ptr<f16>, %arg1: !tt.ptr<f16>, %arg2: !tt.ptr<f32>, %arg3: i32, %arg4: i32, %arg5: i32) attributes {noinline = false} {
    %cst = arith.constant dense<16> : tensor<16x1xi32, #blocked>
    %cst_0 = arith.constant dense<0.000000e+00> : tensor<16x16xf16, #blocked>
    %cst_1 = arith.constant dense<8> : tensor<16x1xi32, #blocked>
    %cst_2 = arith.constant dense<0.000000e+00> : tensor<16x8xf16, #blocked>
    %cst_3 = arith.constant dense<0.000000e+00> : tensor<16x8xf32, #mma>
    %0 = tt.make_range {end = 16 : i32, start = 0 : i32} : tensor<16xi32, #ttg.slice<{dim = 1, parent = #blocked}>>
    %1 = tt.make_range {end = 8 : i32, start = 0 : i32} : tensor<8xi32, #ttg.slice<{dim = 0, parent = #blocked}>>
    %2 = tt.make_range {end = 16 : i32, start = 0 : i32} : tensor<16xi32, #ttg.slice<{dim = 0, parent = #blocked}>>
    %3 = tt.expand_dims %0 {axis = 1 : i32} : tensor<16xi32, #ttg.slice<{dim = 1, parent = #blocked}>> -> tensor<16x1xi32, #blocked>
    %4 = arith.muli %3, %cst : tensor<16x1xi32, #blocked>
    %5 = tt.splat %arg0 : !tt.ptr<f16> -> tensor<16x1x!tt.ptr<f16>, #blocked>
    %6 = tt.addptr %5, %4 : tensor<16x1x!tt.ptr<f16>, #blocked>, tensor<16x1xi32, #blocked>
    %7 = tt.expand_dims %2 {axis = 0 : i32} : tensor<16xi32, #ttg.slice<{dim = 0, parent = #blocked}>> -> tensor<1x16xi32, #blocked>
    %8 = tt.broadcast %6 : tensor<16x1x!tt.ptr<f16>, #blocked> -> tensor<16x16x!tt.ptr<f16>, #blocked>
    %9 = tt.broadcast %7 : tensor<1x16xi32, #blocked> -> tensor<16x16xi32, #blocked>
    %10 = tt.addptr %8, %9 : tensor<16x16x!tt.ptr<f16>, #blocked>, tensor<16x16xi32, #blocked>
    %11 = tt.splat %arg3 : i32 -> tensor<16x1xi32, #blocked>
    %12 = arith.cmpi slt, %3, %11 : tensor<16x1xi32, #blocked>
    %13 = tt.splat %arg5 : i32 -> tensor<1x16xi32, #blocked>
    %14 = arith.cmpi slt, %7, %13 : tensor<1x16xi32, #blocked>
    %15 = tt.broadcast %12 : tensor<16x1xi1, #blocked> -> tensor<16x16xi1, #blocked>
    %16 = tt.broadcast %14 : tensor<1x16xi1, #blocked> -> tensor<16x16xi1, #blocked>
    %17 = arith.andi %15, %16 : tensor<16x16xi1, #blocked>
    %18 = tt.load %10, %17, %cst_0 : tensor<16x16x!tt.ptr<f16>, #blocked>
    %19 = arith.muli %3, %cst_1 : tensor<16x1xi32, #blocked>
    %20 = tt.splat %arg1 : !tt.ptr<f16> -> tensor<16x1x!tt.ptr<f16>, #blocked>
    %21 = tt.addptr %20, %19 : tensor<16x1x!tt.ptr<f16>, #blocked>, tensor<16x1xi32, #blocked>
    %22 = tt.expand_dims %1 {axis = 0 : i32} : tensor<8xi32, #ttg.slice<{dim = 0, parent = #blocked}>> -> tensor<1x8xi32, #blocked>
    %23 = tt.broadcast %21 : tensor<16x1x!tt.ptr<f16>, #blocked> -> tensor<16x8x!tt.ptr<f16>, #blocked>
    %24 = tt.broadcast %22 : tensor<1x8xi32, #blocked> -> tensor<16x8xi32, #blocked>
    %25 = tt.addptr %23, %24 : tensor<16x8x!tt.ptr<f16>, #blocked>, tensor<16x8xi32, #blocked>
    %26 = tt.splat %arg5 : i32 -> tensor<16x1xi32, #blocked>
    %27 = arith.cmpi slt, %3, %26 : tensor<16x1xi32, #blocked>
    %28 = tt.splat %arg4 : i32 -> tensor<1x8xi32, #blocked>
    %29 = arith.cmpi slt, %22, %28 : tensor<1x8xi32, #blocked>
    %30 = tt.broadcast %27 : tensor<16x1xi1, #blocked> -> tensor<16x8xi1, #blocked>
    %31 = tt.broadcast %29 : tensor<1x8xi1, #blocked> -> tensor<16x8xi1, #blocked>
    %32 = arith.andi %30, %31 : tensor<16x8xi1, #blocked>
    %33 = tt.load %25, %32, %cst_2 : tensor<16x8x!tt.ptr<f16>, #blocked>
    %34 = ttg.convert_layout %18 : tensor<16x16xf16, #blocked> -> tensor<16x16xf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 2}>>
    %35 = ttg.convert_layout %33 : tensor<16x8xf16, #blocked> -> tensor<16x8xf16, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 2}>>
    %36 = tt.dot %34, %35, %cst_3, inputPrecision = tf32 : tensor<16x16xf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 2}>> * tensor<16x8xf16, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 2}>> -> tensor<16x8xf32, #mma>
    %37 = ttg.convert_layout %36 : tensor<16x8xf32, #mma> -> tensor<16x8xf32, #blocked>
    %38 = tt.splat %arg2 : !tt.ptr<f32> -> tensor<16x1x!tt.ptr<f32>, #blocked>
    %39 = tt.addptr %38, %19 : tensor<16x1x!tt.ptr<f32>, #blocked>, tensor<16x1xi32, #blocked>
    %40 = tt.broadcast %39 : tensor<16x1x!tt.ptr<f32>, #blocked> -> tensor<16x8x!tt.ptr<f32>, #blocked>
    %41 = tt.addptr %40, %24 : tensor<16x8x!tt.ptr<f32>, #blocked>, tensor<16x8xi32, #blocked>
    %42 = tt.broadcast %12 : tensor<16x1xi1, #blocked> -> tensor<16x8xi1, #blocked>
    %43 = arith.andi %42, %31 : tensor<16x8xi1, #blocked>
    tt.store %41, %37, %43 : tensor<16x8x!tt.ptr<f32>, #blocked>
    tt.return
  }
}
