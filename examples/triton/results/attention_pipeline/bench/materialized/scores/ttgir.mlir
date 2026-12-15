#blocked = #ttg.blocked<{sizePerThread = [8, 1], threadsPerWarp = [8, 4], warpsPerCTA = [1, 4], order = [0, 1]}>
#blocked1 = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [4, 8], warpsPerCTA = [4, 1], order = [1, 0]}>
#blocked2 = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [4, 8], warpsPerCTA = [4, 1], order = [1, 0]}>
#mma = #ttg.nvidia_mma<{versionMajor = 2, versionMinor = 0, warpsPerCTA = [1, 4], instrShape = [16, 8]}>
#shared = #ttg.swizzled_shared<{vec = 8, perPhase = 1, maxPhase = 8, order = [1, 0]}>
#shared1 = #ttg.swizzled_shared<{vec = 8, perPhase = 1, maxPhase = 8, order = [0, 1]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:89", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @materialize_scores(%arg0: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %arg1: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %arg2: !tt.ptr<f32> {tt.divisibility = 16 : i32}) attributes {noinline = false} {
    %cst = arith.constant dense<1.250000e-01> : tensor<16x32xf32, #mma>
    %cst_0 = arith.constant dense<0.000000e+00> : tensor<64x32xf16, #blocked>
    %cst_1 = arith.constant dense<0.000000e+00> : tensor<16x64xf16, #blocked1>
    %c16_i32 = arith.constant 16 : i32
    %c32_i32 = arith.constant 32 : i32
    %cst_2 = arith.constant dense<64> : tensor<16x1xi32, #blocked1>
    %cst_3 = arith.constant dense<1024> : tensor<16x1xi32, #blocked1>
    %cst_4 = arith.constant dense<1024> : tensor<16x1xi32, #blocked2>
    %cst_5 = arith.constant dense<64> : tensor<1x32xi32, #blocked>
    %cst_6 = arith.constant dense<1024> : tensor<1x32xi32, #blocked>
    %cst_7 = arith.constant dense<1024> : tensor<1x32xi32, #blocked2>
    %cst_8 = arith.constant dense<0.000000e+00> : tensor<16x32xf32, #mma>
    %0 = tt.get_program_id x : i32
    %1 = arith.muli %0, %c16_i32 : i32
    %2 = tt.make_range {end = 16 : i32, start = 0 : i32} : tensor<16xi32, #ttg.slice<{dim = 1, parent = #blocked1}>>
    %3 = tt.make_range {end = 16 : i32, start = 0 : i32} : tensor<16xi32, #ttg.slice<{dim = 1, parent = #blocked2}>>
    %4 = tt.splat %1 : i32 -> tensor<16xi32, #ttg.slice<{dim = 1, parent = #blocked1}>>
    %5 = tt.splat %1 : i32 -> tensor<16xi32, #ttg.slice<{dim = 1, parent = #blocked2}>>
    %6 = arith.addi %4, %2 : tensor<16xi32, #ttg.slice<{dim = 1, parent = #blocked1}>>
    %7 = arith.addi %5, %3 : tensor<16xi32, #ttg.slice<{dim = 1, parent = #blocked2}>>
    %8 = tt.get_program_id y : i32
    %9 = arith.muli %8, %c32_i32 : i32
    %10 = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked}>>
    %11 = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked2}>>
    %12 = tt.splat %9 : i32 -> tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked}>>
    %13 = tt.splat %9 : i32 -> tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked2}>>
    %14 = arith.addi %12, %10 : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked}>>
    %15 = arith.addi %13, %11 : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked2}>>
    %16 = tt.expand_dims %6 {axis = 1 : i32} : tensor<16xi32, #ttg.slice<{dim = 1, parent = #blocked1}>> -> tensor<16x1xi32, #blocked1>
    %17 = tt.expand_dims %7 {axis = 1 : i32} : tensor<16xi32, #ttg.slice<{dim = 1, parent = #blocked2}>> -> tensor<16x1xi32, #blocked2>
    %18 = arith.muli %16, %cst_2 : tensor<16x1xi32, #blocked1>
    %19 = tt.splat %arg0 : !tt.ptr<f16> -> tensor<16x1x!tt.ptr<f16>, #blocked1>
    %20 = tt.addptr %19, %18 : tensor<16x1x!tt.ptr<f16>, #blocked1>, tensor<16x1xi32, #blocked1>
    %21 = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 0, parent = #blocked1}>>
    %22 = tt.expand_dims %21 {axis = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 0, parent = #blocked1}>> -> tensor<1x64xi32, #blocked1>
    %23 = tt.broadcast %20 : tensor<16x1x!tt.ptr<f16>, #blocked1> -> tensor<16x64x!tt.ptr<f16>, #blocked1>
    %24 = tt.broadcast %22 : tensor<1x64xi32, #blocked1> -> tensor<16x64xi32, #blocked1>
    %25 = tt.addptr %23, %24 : tensor<16x64x!tt.ptr<f16>, #blocked1>, tensor<16x64xi32, #blocked1>
    %26 = arith.cmpi slt, %16, %cst_3 : tensor<16x1xi32, #blocked1>
    %27 = arith.cmpi slt, %17, %cst_4 : tensor<16x1xi32, #blocked2>
    %28 = tt.broadcast %26 : tensor<16x1xi1, #blocked1> -> tensor<16x64xi1, #blocked1>
    %29 = tt.load %25, %28, %cst_1 : tensor<16x64x!tt.ptr<f16>, #blocked1>
    %30 = ttg.local_alloc %29 : (tensor<16x64xf16, #blocked1>) -> !ttg.memdesc<16x64xf16, #shared, #smem>
    %31 = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 1, parent = #blocked}>>
    %32 = tt.expand_dims %31 {axis = 1 : i32} : tensor<64xi32, #ttg.slice<{dim = 1, parent = #blocked}>> -> tensor<64x1xi32, #blocked>
    %33 = tt.splat %arg1 : !tt.ptr<f16> -> tensor<64x1x!tt.ptr<f16>, #blocked>
    %34 = tt.addptr %33, %32 : tensor<64x1x!tt.ptr<f16>, #blocked>, tensor<64x1xi32, #blocked>
    %35 = tt.expand_dims %14 {axis = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked}>> -> tensor<1x32xi32, #blocked>
    %36 = tt.expand_dims %15 {axis = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked2}>> -> tensor<1x32xi32, #blocked2>
    %37 = arith.muli %35, %cst_5 : tensor<1x32xi32, #blocked>
    %38 = tt.broadcast %34 : tensor<64x1x!tt.ptr<f16>, #blocked> -> tensor<64x32x!tt.ptr<f16>, #blocked>
    %39 = tt.broadcast %37 : tensor<1x32xi32, #blocked> -> tensor<64x32xi32, #blocked>
    %40 = tt.addptr %38, %39 : tensor<64x32x!tt.ptr<f16>, #blocked>, tensor<64x32xi32, #blocked>
    %41 = arith.cmpi slt, %35, %cst_6 : tensor<1x32xi32, #blocked>
    %42 = arith.cmpi slt, %36, %cst_7 : tensor<1x32xi32, #blocked2>
    %43 = tt.broadcast %41 : tensor<1x32xi1, #blocked> -> tensor<64x32xi1, #blocked>
    %44 = tt.load %40, %43, %cst_0 : tensor<64x32x!tt.ptr<f16>, #blocked>
    %45 = ttg.local_alloc %44 : (tensor<64x32xf16, #blocked>) -> !ttg.memdesc<64x32xf16, #shared1, #smem>
    %46 = ttg.local_load %30 : !ttg.memdesc<16x64xf16, #shared, #smem> -> tensor<16x64xf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 2}>>
    %47 = ttg.local_load %45 : !ttg.memdesc<64x32xf16, #shared1, #smem> -> tensor<64x32xf16, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 2}>>
    %48 = tt.dot %46, %47, %cst_8, inputPrecision = tf32 : tensor<16x64xf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 2}>> * tensor<64x32xf16, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 2}>> -> tensor<16x32xf32, #mma>
    %49 = arith.mulf %48, %cst : tensor<16x32xf32, #mma>
    %50 = arith.muli %17, %cst_4 : tensor<16x1xi32, #blocked2>
    %51 = tt.splat %arg2 : !tt.ptr<f32> -> tensor<16x1x!tt.ptr<f32>, #blocked2>
    %52 = tt.addptr %51, %50 : tensor<16x1x!tt.ptr<f32>, #blocked2>, tensor<16x1xi32, #blocked2>
    %53 = tt.broadcast %52 : tensor<16x1x!tt.ptr<f32>, #blocked2> -> tensor<16x32x!tt.ptr<f32>, #blocked2>
    %54 = tt.broadcast %36 : tensor<1x32xi32, #blocked2> -> tensor<16x32xi32, #blocked2>
    %55 = tt.addptr %53, %54 : tensor<16x32x!tt.ptr<f32>, #blocked2>, tensor<16x32xi32, #blocked2>
    %56 = tt.broadcast %27 : tensor<16x1xi1, #blocked2> -> tensor<16x32xi1, #blocked2>
    %57 = tt.broadcast %42 : tensor<1x32xi1, #blocked2> -> tensor<16x32xi1, #blocked2>
    %58 = arith.andi %56, %57 : tensor<16x32xi1, #blocked2>
    %59 = ttg.convert_layout %49 : tensor<16x32xf32, #mma> -> tensor<16x32xf32, #blocked2>
    tt.store %55, %59, %58 : tensor<16x32x!tt.ptr<f32>, #blocked2>
    tt.return
  }
}
