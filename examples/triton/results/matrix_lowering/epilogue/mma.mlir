#blocked = #ttg.blocked<{sizePerThread = [2, 2], threadsPerWarp = [2, 16], warpsPerCTA = [4, 1], order = [1, 0]}>
#blocked1 = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 32], warpsPerCTA = [4, 1], order = [1, 0]}>
#mma = #ttg.nvidia_mma<{versionMajor = 2, versionMinor = 0, warpsPerCTA = [2, 2], instrShape = [16, 8]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:89", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @matmul(%arg0: !tt.ptr<f16>, %arg1: !tt.ptr<f16>, %arg2: !tt.ptr<f32>, %arg3: !tt.ptr<f32>, %arg4: i32, %arg5: i32, %arg6: i32) attributes {noinline = false} {
    %cst = arith.constant dense<0.000000e+00> : tensor<32x32xf32, #blocked>
    %cst_0 = arith.constant dense<2.000000e+00> : tensor<32x32xf32, #blocked>
    %cst_1 = arith.constant dense<0.000000e+00> : tensor<32x32xf16, #blocked1>
    %cst_2 = arith.constant dense<32> : tensor<32x1xi32, #blocked1>
    %cst_3 = arith.constant dense<0.000000e+00> : tensor<32xf32, #ttg.slice<{dim = 0, parent = #blocked}>>
    %0 = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked}>>
    %1 = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked1}>>
    %2 = tt.expand_dims %1 {axis = 1 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked1}>> -> tensor<32x1xi32, #blocked1>
    %3 = arith.muli %2, %cst_2 : tensor<32x1xi32, #blocked1>
    %4 = tt.splat %arg0 : !tt.ptr<f16> -> tensor<32x1x!tt.ptr<f16>, #blocked1>
    %5 = tt.addptr %4, %3 : tensor<32x1x!tt.ptr<f16>, #blocked1>, tensor<32x1xi32, #blocked1>
    %6 = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked1}>>
    %7 = tt.expand_dims %6 {axis = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked1}>> -> tensor<1x32xi32, #blocked1>
    %8 = tt.broadcast %5 : tensor<32x1x!tt.ptr<f16>, #blocked1> -> tensor<32x32x!tt.ptr<f16>, #blocked1>
    %9 = tt.broadcast %7 : tensor<1x32xi32, #blocked1> -> tensor<32x32xi32, #blocked1>
    %10 = tt.addptr %8, %9 : tensor<32x32x!tt.ptr<f16>, #blocked1>, tensor<32x32xi32, #blocked1>
    %11 = tt.splat %arg4 : i32 -> tensor<32x1xi32, #blocked1>
    %12 = arith.cmpi slt, %2, %11 : tensor<32x1xi32, #blocked1>
    %13 = tt.splat %arg6 : i32 -> tensor<1x32xi32, #blocked1>
    %14 = arith.cmpi slt, %7, %13 : tensor<1x32xi32, #blocked1>
    %15 = tt.broadcast %12 : tensor<32x1xi1, #blocked1> -> tensor<32x32xi1, #blocked1>
    %16 = tt.broadcast %14 : tensor<1x32xi1, #blocked1> -> tensor<32x32xi1, #blocked1>
    %17 = arith.andi %15, %16 : tensor<32x32xi1, #blocked1>
    %18 = tt.load %10, %17, %cst_1 : tensor<32x32x!tt.ptr<f16>, #blocked1>
    %19 = tt.splat %arg1 : !tt.ptr<f16> -> tensor<32x1x!tt.ptr<f16>, #blocked1>
    %20 = tt.addptr %19, %3 : tensor<32x1x!tt.ptr<f16>, #blocked1>, tensor<32x1xi32, #blocked1>
    %21 = tt.broadcast %20 : tensor<32x1x!tt.ptr<f16>, #blocked1> -> tensor<32x32x!tt.ptr<f16>, #blocked1>
    %22 = tt.addptr %21, %9 : tensor<32x32x!tt.ptr<f16>, #blocked1>, tensor<32x32xi32, #blocked1>
    %23 = tt.splat %arg6 : i32 -> tensor<32x1xi32, #blocked1>
    %24 = arith.cmpi slt, %2, %23 : tensor<32x1xi32, #blocked1>
    %25 = tt.splat %arg5 : i32 -> tensor<1x32xi32, #blocked1>
    %26 = arith.cmpi slt, %7, %25 : tensor<1x32xi32, #blocked1>
    %27 = tt.broadcast %24 : tensor<32x1xi1, #blocked1> -> tensor<32x32xi1, #blocked1>
    %28 = tt.broadcast %26 : tensor<1x32xi1, #blocked1> -> tensor<32x32xi1, #blocked1>
    %29 = arith.andi %27, %28 : tensor<32x32xi1, #blocked1>
    %30 = tt.load %22, %29, %cst_1 : tensor<32x32x!tt.ptr<f16>, #blocked1>
    %31 = ttg.convert_layout %18 : tensor<32x32xf16, #blocked1> -> tensor<32x32xf16, #ttg.dot_op<{opIdx = 0, parent = #blocked}>>
    %32 = ttg.convert_layout %30 : tensor<32x32xf16, #blocked1> -> tensor<32x32xf16, #ttg.dot_op<{opIdx = 1, parent = #blocked}>>
    %33 = ttg.convert_layout %cst : tensor<32x32xf32, #blocked> -> tensor<32x32xf32, #mma>
    %34 = ttg.convert_layout %31 : tensor<32x32xf16, #ttg.dot_op<{opIdx = 0, parent = #blocked}>> -> tensor<32x32xf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 2}>>
    %35 = ttg.convert_layout %32 : tensor<32x32xf16, #ttg.dot_op<{opIdx = 1, parent = #blocked}>> -> tensor<32x32xf16, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 2}>>
    %36 = tt.dot %34, %35, %33 : tensor<32x32xf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 2}>> * tensor<32x32xf16, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 2}>> -> tensor<32x32xf32, #mma>
    %37 = ttg.convert_layout %36 : tensor<32x32xf32, #mma> -> tensor<32x32xf32, #blocked>
    %38 = tt.splat %arg2 : !tt.ptr<f32> -> tensor<32x!tt.ptr<f32>, #ttg.slice<{dim = 0, parent = #blocked}>>
    %39 = tt.addptr %38, %0 : tensor<32x!tt.ptr<f32>, #ttg.slice<{dim = 0, parent = #blocked}>>, tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked}>>
    %40 = tt.splat %arg5 : i32 -> tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked}>>
    %41 = arith.cmpi slt, %0, %40 : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked}>>
    %42 = tt.load %39, %41, %cst_3 : tensor<32x!tt.ptr<f32>, #ttg.slice<{dim = 0, parent = #blocked}>>
    %43 = arith.mulf %37, %cst_0 : tensor<32x32xf32, #blocked>
    %44 = tt.expand_dims %42 {axis = 0 : i32} : tensor<32xf32, #ttg.slice<{dim = 0, parent = #blocked}>> -> tensor<1x32xf32, #blocked>
    %45 = tt.broadcast %44 : tensor<1x32xf32, #blocked> -> tensor<32x32xf32, #blocked>
    %46 = arith.addf %43, %45 : tensor<32x32xf32, #blocked>
    %47 = arith.maxnumf %46, %cst : tensor<32x32xf32, #blocked>
    %48 = tt.splat %arg3 : !tt.ptr<f32> -> tensor<32x1x!tt.ptr<f32>, #blocked1>
    %49 = tt.addptr %48, %3 : tensor<32x1x!tt.ptr<f32>, #blocked1>, tensor<32x1xi32, #blocked1>
    %50 = tt.broadcast %49 : tensor<32x1x!tt.ptr<f32>, #blocked1> -> tensor<32x32x!tt.ptr<f32>, #blocked1>
    %51 = tt.addptr %50, %9 : tensor<32x32x!tt.ptr<f32>, #blocked1>, tensor<32x32xi32, #blocked1>
    %52 = arith.andi %15, %28 : tensor<32x32xi1, #blocked1>
    %53 = ttg.convert_layout %47 : tensor<32x32xf32, #blocked> -> tensor<32x32xf32, #blocked1>
    tt.store %51, %53, %52 : tensor<32x32x!tt.ptr<f32>, #blocked1>
    tt.return
  }
}

