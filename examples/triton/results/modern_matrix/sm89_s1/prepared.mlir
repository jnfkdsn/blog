#blocked = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [2, 16], warpsPerCTA = [4, 1], order = [1, 0]}>
#blocked1 = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [8, 4], warpsPerCTA = [4, 1], order = [1, 0]}>
#blocked2 = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [4, 8], warpsPerCTA = [4, 1], order = [1, 0]}>
#mma = #ttg.nvidia_mma<{versionMajor = 2, versionMinor = 0, warpsPerCTA = [2, 2], instrShape = [16, 8]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:89", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @gemm(%arg0: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %arg1: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %arg2: !tt.ptr<f32> {tt.divisibility = 16 : i32}) attributes {noinline = false} {
    %cst = arith.constant dense<64> : tensor<64x1xi32, #blocked>
    %cst_0 = arith.constant dense<128> : tensor<64x1xi64, #blocked1>
    %cst_1 = arith.constant dense<0> : tensor<64x1xi64, #blocked1>
    %cst_2 = arith.constant dense<64> : tensor<64x1xi64, #blocked1>
    %cst_3 = arith.constant dense<0> : tensor<1x32xi64, #blocked1>
    %cst_4 = arith.constant dense<128> : tensor<1x32xi64, #blocked1>
    %cst_5 = arith.constant dense<64> : tensor<32x1xi64, #blocked2>
    %cst_6 = arith.constant dense<0> : tensor<32x1xi64, #blocked2>
    %cst_7 = arith.constant dense<128> : tensor<32x1xi64, #blocked2>
    %cst_8 = arith.constant dense<0> : tensor<1x64xi64, #blocked2>
    %cst_9 = arith.constant dense<64> : tensor<1x64xi64, #blocked2>
    %c128_i32 = arith.constant 128 : i32
    %cst_10 = arith.constant dense<0.000000e+00> : tensor<64x32xf16, #blocked1>
    %cst_11 = arith.constant dense<0.000000e+00> : tensor<32x64xf16, #blocked2>
    %c32_i32 = arith.constant 32 : i32
    %c0_i32 = arith.constant 0 : i32
    %cst_12 = arith.constant dense<0.000000e+00> : tensor<64x64xf32, #mma>
    %0 = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 1, parent = #blocked1}>>
    %1 = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 0, parent = #blocked2}>>
    %2 = arith.extsi %0 : tensor<64xi32, #ttg.slice<{dim = 1, parent = #blocked1}>> to tensor<64xi64, #ttg.slice<{dim = 1, parent = #blocked1}>>
    %3 = arith.extsi %1 : tensor<64xi32, #ttg.slice<{dim = 0, parent = #blocked2}>> to tensor<64xi64, #ttg.slice<{dim = 0, parent = #blocked2}>>
    %4 = tt.expand_dims %2 {axis = 1 : i32} : tensor<64xi64, #ttg.slice<{dim = 1, parent = #blocked1}>> -> tensor<64x1xi64, #blocked1>
    %5 = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked1}>>
    %6 = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked2}>>
    %7 = arith.extsi %5 : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked1}>> to tensor<32xi64, #ttg.slice<{dim = 0, parent = #blocked1}>>
    %8 = arith.extsi %6 : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked2}>> to tensor<32xi64, #ttg.slice<{dim = 1, parent = #blocked2}>>
    %9 = tt.splat %arg0 : !tt.ptr<f16> -> tensor<64x32x!tt.ptr<f16>, #blocked1>
    %10 = arith.muli %4, %cst_0 : tensor<64x1xi64, #blocked1>
    %11 = tt.broadcast %10 : tensor<64x1xi64, #blocked1> -> tensor<64x32xi64, #blocked1>
    %12 = arith.cmpi sge, %4, %cst_1 : tensor<64x1xi64, #blocked1>
    %13 = arith.cmpi slt, %4, %cst_2 : tensor<64x1xi64, #blocked1>
    %14 = arith.andi %12, %13 : tensor<64x1xi1, #blocked1>
    %15 = tt.broadcast %14 : tensor<64x1xi1, #blocked1> -> tensor<64x32xi1, #blocked1>
    %16 = tt.expand_dims %3 {axis = 0 : i32} : tensor<64xi64, #ttg.slice<{dim = 0, parent = #blocked2}>> -> tensor<1x64xi64, #blocked2>
    %17 = tt.splat %arg1 : !tt.ptr<f16> -> tensor<32x64x!tt.ptr<f16>, #blocked2>
    %18 = tt.broadcast %16 : tensor<1x64xi64, #blocked2> -> tensor<32x64xi64, #blocked2>
    %19 = arith.cmpi sge, %16, %cst_8 : tensor<1x64xi64, #blocked2>
    %20 = arith.cmpi slt, %16, %cst_9 : tensor<1x64xi64, #blocked2>
    %21 = arith.andi %19, %20 : tensor<1x64xi1, #blocked2>
    %22 = tt.broadcast %21 : tensor<1x64xi1, #blocked2> -> tensor<32x64xi1, #blocked2>
    %23 = scf.for %arg3 = %c0_i32 to %c128_i32 step %c32_i32 iter_args(%arg4 = %cst_12) -> (tensor<64x64xf32, #mma>)  : i32 {
      %35 = arith.extsi %arg3 : i32 to i64
      %36 = tt.splat %35 : i64 -> tensor<32xi64, #ttg.slice<{dim = 0, parent = #blocked1}>>
      %37 = tt.splat %35 : i64 -> tensor<32xi64, #ttg.slice<{dim = 1, parent = #blocked2}>>
      %38 = arith.addi %36, %7 : tensor<32xi64, #ttg.slice<{dim = 0, parent = #blocked1}>>
      %39 = arith.addi %37, %8 : tensor<32xi64, #ttg.slice<{dim = 1, parent = #blocked2}>>
      %40 = tt.expand_dims %38 {axis = 0 : i32} : tensor<32xi64, #ttg.slice<{dim = 0, parent = #blocked1}>> -> tensor<1x32xi64, #blocked1>
      %41 = tt.broadcast %40 : tensor<1x32xi64, #blocked1> -> tensor<64x32xi64, #blocked1>
      %42 = arith.addi %11, %41 : tensor<64x32xi64, #blocked1>
      %43 = tt.addptr %9, %42 : tensor<64x32x!tt.ptr<f16>, #blocked1>, tensor<64x32xi64, #blocked1>
      %44 = arith.cmpi sge, %40, %cst_3 : tensor<1x32xi64, #blocked1>
      %45 = arith.cmpi slt, %40, %cst_4 : tensor<1x32xi64, #blocked1>
      %46 = arith.andi %44, %45 : tensor<1x32xi1, #blocked1>
      %47 = tt.broadcast %46 : tensor<1x32xi1, #blocked1> -> tensor<64x32xi1, #blocked1>
      %48 = arith.andi %15, %47 : tensor<64x32xi1, #blocked1>
      %49 = tt.load %43, %48, %cst_10 : tensor<64x32x!tt.ptr<f16>, #blocked1>
      %50 = tt.expand_dims %39 {axis = 1 : i32} : tensor<32xi64, #ttg.slice<{dim = 1, parent = #blocked2}>> -> tensor<32x1xi64, #blocked2>
      %51 = arith.muli %50, %cst_5 : tensor<32x1xi64, #blocked2>
      %52 = tt.broadcast %51 : tensor<32x1xi64, #blocked2> -> tensor<32x64xi64, #blocked2>
      %53 = arith.addi %52, %18 : tensor<32x64xi64, #blocked2>
      %54 = tt.addptr %17, %53 : tensor<32x64x!tt.ptr<f16>, #blocked2>, tensor<32x64xi64, #blocked2>
      %55 = arith.cmpi sge, %50, %cst_6 : tensor<32x1xi64, #blocked2>
      %56 = arith.cmpi slt, %50, %cst_7 : tensor<32x1xi64, #blocked2>
      %57 = arith.andi %55, %56 : tensor<32x1xi1, #blocked2>
      %58 = tt.broadcast %57 : tensor<32x1xi1, #blocked2> -> tensor<32x64xi1, #blocked2>
      %59 = arith.andi %58, %22 : tensor<32x64xi1, #blocked2>
      %60 = tt.load %54, %59, %cst_11 : tensor<32x64x!tt.ptr<f16>, #blocked2>
      %61 = ttg.convert_layout %49 : tensor<64x32xf16, #blocked1> -> tensor<64x32xf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 2}>>
      %62 = ttg.convert_layout %60 : tensor<32x64xf16, #blocked2> -> tensor<32x64xf16, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 2}>>
      %63 = tt.dot %61, %62, %arg4, inputPrecision = tf32 : tensor<64x32xf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 2}>> * tensor<32x64xf16, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 2}>> -> tensor<64x64xf32, #mma>
      scf.yield %63 : tensor<64x64xf32, #mma>
    }
    %24 = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 1, parent = #blocked}>>
    %25 = tt.expand_dims %24 {axis = 1 : i32} : tensor<64xi32, #ttg.slice<{dim = 1, parent = #blocked}>> -> tensor<64x1xi32, #blocked>
    %26 = arith.muli %25, %cst : tensor<64x1xi32, #blocked>
    %27 = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 0, parent = #blocked}>>
    %28 = tt.expand_dims %27 {axis = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 0, parent = #blocked}>> -> tensor<1x64xi32, #blocked>
    %29 = tt.broadcast %26 : tensor<64x1xi32, #blocked> -> tensor<64x64xi32, #blocked>
    %30 = tt.broadcast %28 : tensor<1x64xi32, #blocked> -> tensor<64x64xi32, #blocked>
    %31 = arith.addi %29, %30 : tensor<64x64xi32, #blocked>
    %32 = tt.splat %arg2 : !tt.ptr<f32> -> tensor<64x64x!tt.ptr<f32>, #blocked>
    %33 = tt.addptr %32, %31 : tensor<64x64x!tt.ptr<f32>, #blocked>, tensor<64x64xi32, #blocked>
    %34 = ttg.convert_layout %23 : tensor<64x64xf32, #mma> -> tensor<64x64xf32, #blocked>
    tt.store %33, %34 : tensor<64x64x!tt.ptr<f32>, #blocked>
    tt.return
  }
}

