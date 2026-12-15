#blocked = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [4, 8], warpsPerCTA = [4, 1], order = [1, 0]}>
#blocked1 = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [8, 4], warpsPerCTA = [4, 1], order = [1, 0]}>
#blocked2 = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [2, 16], warpsPerCTA = [4, 1], order = [1, 0]}>
#mma = #ttg.nvidia_mma<{versionMajor = 2, versionMinor = 0, warpsPerCTA = [2, 2], instrShape = [16, 8]}>
#shared = #ttg.swizzled_shared<{vec = 8, perPhase = 2, maxPhase = 4, order = [1, 0]}>
#shared1 = #ttg.swizzled_shared<{vec = 8, perPhase = 1, maxPhase = 8, order = [1, 0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:89", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @gemm(%arg0: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %arg1: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %arg2: !tt.ptr<f32> {tt.divisibility = 16 : i32}) attributes {noinline = false} {
    %cst = arith.constant dense<0.000000e+00> : tensor<64x64xf32, #mma>
    %c0_i32 = arith.constant 0 : i32
    %c32_i32 = arith.constant 32 : i32
    %cst_0 = arith.constant dense<0.000000e+00> : tensor<32x64xf16, #blocked>
    %cst_1 = arith.constant dense<0.000000e+00> : tensor<64x32xf16, #blocked1>
    %c128_i32 = arith.constant 128 : i32
    %cst_2 = arith.constant dense<64> : tensor<1x64xi64, #blocked>
    %cst_3 = arith.constant dense<0> : tensor<1x64xi64, #blocked>
    %cst_4 = arith.constant dense<128> : tensor<32x1xi64, #blocked>
    %cst_5 = arith.constant dense<0> : tensor<32x1xi64, #blocked>
    %cst_6 = arith.constant dense<64> : tensor<32x1xi64, #blocked>
    %cst_7 = arith.constant dense<128> : tensor<1x32xi64, #blocked1>
    %cst_8 = arith.constant dense<0> : tensor<1x32xi64, #blocked1>
    %cst_9 = arith.constant dense<64> : tensor<64x1xi64, #blocked1>
    %cst_10 = arith.constant dense<0> : tensor<64x1xi64, #blocked1>
    %cst_11 = arith.constant dense<128> : tensor<64x1xi64, #blocked1>
    %cst_12 = arith.constant dense<64> : tensor<64x1xi32, #blocked2>
    %0 = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 1, parent = #blocked1}>>
    %1 = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 0, parent = #blocked}>>
    %2 = arith.extsi %0 : tensor<64xi32, #ttg.slice<{dim = 1, parent = #blocked1}>> to tensor<64xi64, #ttg.slice<{dim = 1, parent = #blocked1}>>
    %3 = arith.extsi %1 : tensor<64xi32, #ttg.slice<{dim = 0, parent = #blocked}>> to tensor<64xi64, #ttg.slice<{dim = 0, parent = #blocked}>>
    %4 = tt.expand_dims %2 {axis = 1 : i32} : tensor<64xi64, #ttg.slice<{dim = 1, parent = #blocked1}>> -> tensor<64x1xi64, #blocked1>
    %5 = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked1}>>
    %6 = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked}>>
    %7 = arith.extsi %5 : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked1}>> to tensor<32xi64, #ttg.slice<{dim = 0, parent = #blocked1}>>
    %8 = arith.extsi %6 : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked}>> to tensor<32xi64, #ttg.slice<{dim = 1, parent = #blocked}>>
    %9 = tt.splat %arg0 : !tt.ptr<f16> -> tensor<64x32x!tt.ptr<f16>, #blocked1>
    %10 = arith.muli %4, %cst_11 : tensor<64x1xi64, #blocked1>
    %11 = tt.broadcast %10 : tensor<64x1xi64, #blocked1> -> tensor<64x32xi64, #blocked1>
    %12 = arith.cmpi sge, %4, %cst_10 : tensor<64x1xi64, #blocked1>
    %13 = arith.cmpi slt, %4, %cst_9 : tensor<64x1xi64, #blocked1>
    %14 = arith.andi %12, %13 : tensor<64x1xi1, #blocked1>
    %15 = tt.broadcast %14 : tensor<64x1xi1, #blocked1> -> tensor<64x32xi1, #blocked1>
    %16 = tt.expand_dims %3 {axis = 0 : i32} : tensor<64xi64, #ttg.slice<{dim = 0, parent = #blocked}>> -> tensor<1x64xi64, #blocked>
    %17 = tt.splat %arg1 : !tt.ptr<f16> -> tensor<32x64x!tt.ptr<f16>, #blocked>
    %18 = tt.broadcast %16 : tensor<1x64xi64, #blocked> -> tensor<32x64xi64, #blocked>
    %19 = arith.cmpi sge, %16, %cst_3 : tensor<1x64xi64, #blocked>
    %20 = arith.cmpi slt, %16, %cst_2 : tensor<1x64xi64, #blocked>
    %21 = arith.andi %19, %20 : tensor<1x64xi1, #blocked>
    %22 = tt.broadcast %21 : tensor<1x64xi1, #blocked> -> tensor<32x64xi1, #blocked>
    %23 = scf.for %arg3 = %c0_i32 to %c128_i32 step %c32_i32 iter_args(%arg4 = %cst) -> (tensor<64x64xf32, #mma>)  : i32 {
      %35 = arith.extsi %arg3 : i32 to i64
      %36 = tt.splat %35 : i64 -> tensor<32xi64, #ttg.slice<{dim = 0, parent = #blocked1}>>
      %37 = tt.splat %35 : i64 -> tensor<32xi64, #ttg.slice<{dim = 1, parent = #blocked}>>
      %38 = arith.addi %36, %7 : tensor<32xi64, #ttg.slice<{dim = 0, parent = #blocked1}>>
      %39 = arith.addi %37, %8 : tensor<32xi64, #ttg.slice<{dim = 1, parent = #blocked}>>
      %40 = tt.expand_dims %38 {axis = 0 : i32} : tensor<32xi64, #ttg.slice<{dim = 0, parent = #blocked1}>> -> tensor<1x32xi64, #blocked1>
      %41 = tt.broadcast %40 : tensor<1x32xi64, #blocked1> -> tensor<64x32xi64, #blocked1>
      %42 = arith.addi %11, %41 : tensor<64x32xi64, #blocked1>
      %43 = tt.addptr %9, %42 : tensor<64x32x!tt.ptr<f16>, #blocked1>, tensor<64x32xi64, #blocked1>
      %44 = arith.cmpi sge, %40, %cst_8 : tensor<1x32xi64, #blocked1>
      %45 = arith.cmpi slt, %40, %cst_7 : tensor<1x32xi64, #blocked1>
      %46 = arith.andi %44, %45 : tensor<1x32xi1, #blocked1>
      %47 = tt.broadcast %46 : tensor<1x32xi1, #blocked1> -> tensor<64x32xi1, #blocked1>
      %48 = arith.andi %15, %47 : tensor<64x32xi1, #blocked1>
      %49 = tt.load %43, %48, %cst_1 : tensor<64x32x!tt.ptr<f16>, #blocked1>
      %50 = ttg.local_alloc %49 : (tensor<64x32xf16, #blocked1>) -> !ttg.memdesc<64x32xf16, #shared, #smem>
      %51 = tt.expand_dims %39 {axis = 1 : i32} : tensor<32xi64, #ttg.slice<{dim = 1, parent = #blocked}>> -> tensor<32x1xi64, #blocked>
      %52 = arith.muli %51, %cst_6 : tensor<32x1xi64, #blocked>
      %53 = tt.broadcast %52 : tensor<32x1xi64, #blocked> -> tensor<32x64xi64, #blocked>
      %54 = arith.addi %53, %18 : tensor<32x64xi64, #blocked>
      %55 = tt.addptr %17, %54 : tensor<32x64x!tt.ptr<f16>, #blocked>, tensor<32x64xi64, #blocked>
      %56 = arith.cmpi sge, %51, %cst_5 : tensor<32x1xi64, #blocked>
      %57 = arith.cmpi slt, %51, %cst_4 : tensor<32x1xi64, #blocked>
      %58 = arith.andi %56, %57 : tensor<32x1xi1, #blocked>
      %59 = tt.broadcast %58 : tensor<32x1xi1, #blocked> -> tensor<32x64xi1, #blocked>
      %60 = arith.andi %59, %22 : tensor<32x64xi1, #blocked>
      %61 = tt.load %55, %60, %cst_0 : tensor<32x64x!tt.ptr<f16>, #blocked>
      %62 = ttg.local_alloc %61 : (tensor<32x64xf16, #blocked>) -> !ttg.memdesc<32x64xf16, #shared1, #smem>
      %63 = ttg.local_load %50 : !ttg.memdesc<64x32xf16, #shared, #smem> -> tensor<64x32xf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 2}>>
      %64 = ttg.local_load %62 : !ttg.memdesc<32x64xf16, #shared1, #smem> -> tensor<32x64xf16, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 2}>>
      %65 = tt.dot %63, %64, %arg4, inputPrecision = tf32 : tensor<64x32xf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 2}>> * tensor<32x64xf16, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 2}>> -> tensor<64x64xf32, #mma>
      scf.yield %65 : tensor<64x64xf32, #mma>
    }
    %24 = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 1, parent = #blocked2}>>
    %25 = tt.expand_dims %24 {axis = 1 : i32} : tensor<64xi32, #ttg.slice<{dim = 1, parent = #blocked2}>> -> tensor<64x1xi32, #blocked2>
    %26 = arith.muli %25, %cst_12 : tensor<64x1xi32, #blocked2>
    %27 = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 0, parent = #blocked2}>>
    %28 = tt.expand_dims %27 {axis = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 0, parent = #blocked2}>> -> tensor<1x64xi32, #blocked2>
    %29 = tt.broadcast %26 : tensor<64x1xi32, #blocked2> -> tensor<64x64xi32, #blocked2>
    %30 = tt.broadcast %28 : tensor<1x64xi32, #blocked2> -> tensor<64x64xi32, #blocked2>
    %31 = arith.addi %29, %30 : tensor<64x64xi32, #blocked2>
    %32 = tt.splat %arg2 : !tt.ptr<f32> -> tensor<64x64x!tt.ptr<f32>, #blocked2>
    %33 = tt.addptr %32, %31 : tensor<64x64x!tt.ptr<f32>, #blocked2>, tensor<64x64xi32, #blocked2>
    %34 = ttg.convert_layout %23 : tensor<64x64xf32, #mma> -> tensor<64x64xf32, #blocked2>
    tt.store %33, %34 : tensor<64x64x!tt.ptr<f32>, #blocked2>
    tt.return
  }
}
