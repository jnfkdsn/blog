#blocked = #ttg.blocked<{sizePerThread = [4, 4], threadsPerWarp = [2, 16], warpsPerCTA = [4, 1], order = [1, 0]}>
#blocked1 = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [4, 8], warpsPerCTA = [4, 1], order = [1, 0]}>
#blocked2 = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [8, 4], warpsPerCTA = [4, 1], order = [1, 0]}>
#blocked3 = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [2, 16], warpsPerCTA = [4, 1], order = [1, 0]}>
#mma = #ttg.nvidia_mma<{versionMajor = 2, versionMinor = 0, warpsPerCTA = [2, 2], instrShape = [16, 8]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:89", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @gemm(%arg0: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %arg1: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %arg2: !tt.ptr<f32> {tt.divisibility = 16 : i32}) attributes {noinline = false} {
    %cst = arith.constant dense<0.000000e+00> : tensor<64x64xf32, #blocked>
    %c0_i32 = arith.constant 0 : i32
    %c32_i32 = arith.constant 32 : i32
    %cst_0 = arith.constant dense<0.000000e+00> : tensor<32x64xf16, #blocked1>
    %cst_1 = arith.constant dense<0.000000e+00> : tensor<64x32xf16, #blocked2>
    %c128_i32 = arith.constant 128 : i32
    %cst_2 = arith.constant dense<64> : tensor<1x64xi64, #blocked1>
    %cst_3 = arith.constant dense<0> : tensor<1x64xi64, #blocked1>
    %cst_4 = arith.constant dense<128> : tensor<32x1xi64, #blocked1>
    %cst_5 = arith.constant dense<0> : tensor<32x1xi64, #blocked1>
    %cst_6 = arith.constant dense<64> : tensor<32x1xi64, #blocked1>
    %cst_7 = arith.constant dense<128> : tensor<1x32xi64, #blocked2>
    %cst_8 = arith.constant dense<0> : tensor<1x32xi64, #blocked2>
    %cst_9 = arith.constant dense<64> : tensor<64x1xi64, #blocked2>
    %cst_10 = arith.constant dense<0> : tensor<64x1xi64, #blocked2>
    %cst_11 = arith.constant dense<128> : tensor<64x1xi64, #blocked2>
    %cst_12 = arith.constant dense<64> : tensor<64x1xi32, #blocked3>
    %0 = scf.for %arg3 = %c0_i32 to %c128_i32 step %c32_i32 iter_args(%arg4 = %cst) -> (tensor<64x64xf32, #blocked>)  : i32 {
      %12 = arith.extsi %arg3 : i32 to i64
      %13 = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 1, parent = #blocked2}>>
      %14 = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 0, parent = #blocked1}>>
      %15 = arith.extsi %13 : tensor<64xi32, #ttg.slice<{dim = 1, parent = #blocked2}>> to tensor<64xi64, #ttg.slice<{dim = 1, parent = #blocked2}>>
      %16 = arith.extsi %14 : tensor<64xi32, #ttg.slice<{dim = 0, parent = #blocked1}>> to tensor<64xi64, #ttg.slice<{dim = 0, parent = #blocked1}>>
      %17 = tt.expand_dims %15 {axis = 1 : i32} : tensor<64xi64, #ttg.slice<{dim = 1, parent = #blocked2}>> -> tensor<64x1xi64, #blocked2>
      %18 = tt.splat %12 : i64 -> tensor<32xi64, #ttg.slice<{dim = 0, parent = #blocked2}>>
      %19 = tt.splat %12 : i64 -> tensor<32xi64, #ttg.slice<{dim = 1, parent = #blocked1}>>
      %20 = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked2}>>
      %21 = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked1}>>
      %22 = arith.extsi %20 : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked2}>> to tensor<32xi64, #ttg.slice<{dim = 0, parent = #blocked2}>>
      %23 = arith.extsi %21 : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked1}>> to tensor<32xi64, #ttg.slice<{dim = 1, parent = #blocked1}>>
      %24 = arith.addi %18, %22 : tensor<32xi64, #ttg.slice<{dim = 0, parent = #blocked2}>>
      %25 = arith.addi %19, %23 : tensor<32xi64, #ttg.slice<{dim = 1, parent = #blocked1}>>
      %26 = tt.expand_dims %24 {axis = 0 : i32} : tensor<32xi64, #ttg.slice<{dim = 0, parent = #blocked2}>> -> tensor<1x32xi64, #blocked2>
      %27 = tt.splat %arg0 : !tt.ptr<f16> -> tensor<64x32x!tt.ptr<f16>, #blocked2>
      %28 = arith.muli %17, %cst_11 : tensor<64x1xi64, #blocked2>
      %29 = tt.broadcast %28 : tensor<64x1xi64, #blocked2> -> tensor<64x32xi64, #blocked2>
      %30 = tt.broadcast %26 : tensor<1x32xi64, #blocked2> -> tensor<64x32xi64, #blocked2>
      %31 = arith.addi %29, %30 : tensor<64x32xi64, #blocked2>
      %32 = tt.addptr %27, %31 : tensor<64x32x!tt.ptr<f16>, #blocked2>, tensor<64x32xi64, #blocked2>
      %33 = arith.cmpi sge, %17, %cst_10 : tensor<64x1xi64, #blocked2>
      %34 = arith.cmpi slt, %17, %cst_9 : tensor<64x1xi64, #blocked2>
      %35 = arith.andi %33, %34 : tensor<64x1xi1, #blocked2>
      %36 = tt.broadcast %35 : tensor<64x1xi1, #blocked2> -> tensor<64x32xi1, #blocked2>
      %37 = arith.cmpi sge, %26, %cst_8 : tensor<1x32xi64, #blocked2>
      %38 = arith.cmpi slt, %26, %cst_7 : tensor<1x32xi64, #blocked2>
      %39 = arith.andi %37, %38 : tensor<1x32xi1, #blocked2>
      %40 = tt.broadcast %39 : tensor<1x32xi1, #blocked2> -> tensor<64x32xi1, #blocked2>
      %41 = arith.andi %36, %40 : tensor<64x32xi1, #blocked2>
      %42 = tt.load %32, %41, %cst_1 : tensor<64x32x!tt.ptr<f16>, #blocked2>
      %43 = tt.expand_dims %25 {axis = 1 : i32} : tensor<32xi64, #ttg.slice<{dim = 1, parent = #blocked1}>> -> tensor<32x1xi64, #blocked1>
      %44 = tt.expand_dims %16 {axis = 0 : i32} : tensor<64xi64, #ttg.slice<{dim = 0, parent = #blocked1}>> -> tensor<1x64xi64, #blocked1>
      %45 = tt.splat %arg1 : !tt.ptr<f16> -> tensor<32x64x!tt.ptr<f16>, #blocked1>
      %46 = arith.muli %43, %cst_6 : tensor<32x1xi64, #blocked1>
      %47 = tt.broadcast %46 : tensor<32x1xi64, #blocked1> -> tensor<32x64xi64, #blocked1>
      %48 = tt.broadcast %44 : tensor<1x64xi64, #blocked1> -> tensor<32x64xi64, #blocked1>
      %49 = arith.addi %47, %48 : tensor<32x64xi64, #blocked1>
      %50 = tt.addptr %45, %49 : tensor<32x64x!tt.ptr<f16>, #blocked1>, tensor<32x64xi64, #blocked1>
      %51 = arith.cmpi sge, %43, %cst_5 : tensor<32x1xi64, #blocked1>
      %52 = arith.cmpi slt, %43, %cst_4 : tensor<32x1xi64, #blocked1>
      %53 = arith.andi %51, %52 : tensor<32x1xi1, #blocked1>
      %54 = tt.broadcast %53 : tensor<32x1xi1, #blocked1> -> tensor<32x64xi1, #blocked1>
      %55 = arith.cmpi sge, %44, %cst_3 : tensor<1x64xi64, #blocked1>
      %56 = arith.cmpi slt, %44, %cst_2 : tensor<1x64xi64, #blocked1>
      %57 = arith.andi %55, %56 : tensor<1x64xi1, #blocked1>
      %58 = tt.broadcast %57 : tensor<1x64xi1, #blocked1> -> tensor<32x64xi1, #blocked1>
      %59 = arith.andi %54, %58 : tensor<32x64xi1, #blocked1>
      %60 = tt.load %50, %59, %cst_0 : tensor<32x64x!tt.ptr<f16>, #blocked1>
      %61 = ttg.convert_layout %42 : tensor<64x32xf16, #blocked2> -> tensor<64x32xf16, #ttg.dot_op<{opIdx = 0, parent = #blocked}>>
      %62 = ttg.convert_layout %60 : tensor<32x64xf16, #blocked1> -> tensor<32x64xf16, #ttg.dot_op<{opIdx = 1, parent = #blocked}>>
      %63 = ttg.convert_layout %arg4 : tensor<64x64xf32, #blocked> -> tensor<64x64xf32, #mma>
      %64 = ttg.convert_layout %61 : tensor<64x32xf16, #ttg.dot_op<{opIdx = 0, parent = #blocked}>> -> tensor<64x32xf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 2}>>
      %65 = ttg.convert_layout %62 : tensor<32x64xf16, #ttg.dot_op<{opIdx = 1, parent = #blocked}>> -> tensor<32x64xf16, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 2}>>
      %66 = tt.dot %64, %65, %63, inputPrecision = tf32 : tensor<64x32xf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 2}>> * tensor<32x64xf16, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 2}>> -> tensor<64x64xf32, #mma>
      %67 = ttg.convert_layout %66 : tensor<64x64xf32, #mma> -> tensor<64x64xf32, #blocked>
      scf.yield %67 : tensor<64x64xf32, #blocked>
    }
    %1 = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 1, parent = #blocked3}>>
    %2 = tt.expand_dims %1 {axis = 1 : i32} : tensor<64xi32, #ttg.slice<{dim = 1, parent = #blocked3}>> -> tensor<64x1xi32, #blocked3>
    %3 = arith.muli %2, %cst_12 : tensor<64x1xi32, #blocked3>
    %4 = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 0, parent = #blocked3}>>
    %5 = tt.expand_dims %4 {axis = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 0, parent = #blocked3}>> -> tensor<1x64xi32, #blocked3>
    %6 = tt.broadcast %3 : tensor<64x1xi32, #blocked3> -> tensor<64x64xi32, #blocked3>
    %7 = tt.broadcast %5 : tensor<1x64xi32, #blocked3> -> tensor<64x64xi32, #blocked3>
    %8 = arith.addi %6, %7 : tensor<64x64xi32, #blocked3>
    %9 = tt.splat %arg2 : !tt.ptr<f32> -> tensor<64x64x!tt.ptr<f32>, #blocked3>
    %10 = tt.addptr %9, %8 : tensor<64x64x!tt.ptr<f32>, #blocked3>, tensor<64x64xi32, #blocked3>
    %11 = ttg.convert_layout %0 : tensor<64x64xf32, #blocked> -> tensor<64x64xf32, #blocked3>
    tt.store %10, %11 : tensor<64x64x!tt.ptr<f32>, #blocked3>
    tt.return
  }
}

