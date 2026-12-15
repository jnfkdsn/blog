#blocked = #ttg.blocked<{sizePerThread = [4, 4], threadsPerWarp = [1, 32], warpsPerCTA = [4, 1], order = [1, 0]}>
#blocked1 = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [2, 16], warpsPerCTA = [4, 1], order = [1, 0]}>
#blocked2 = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [8, 4], warpsPerCTA = [4, 1], order = [1, 0]}>
#blocked3 = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [1, 32], warpsPerCTA = [4, 1], order = [1, 0]}>
#mma = #ttg.nvidia_mma<{versionMajor = 2, versionMinor = 0, warpsPerCTA = [1, 4], instrShape = [16, 8]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:89", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @matmul(%arg0: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %arg1: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %arg2: !tt.ptr<f32> {tt.divisibility = 16 : i32}, %arg3: !tt.ptr<f32> {tt.divisibility = 16 : i32}) attributes {noinline = false} {
    %cst = arith.constant dense<0.000000e+00> : tensor<64x128xf32, #blocked>
    %cst_0 = arith.constant dense<0.000000e+00> : tensor<32x128xf16, #blocked1>
    %cst_1 = arith.constant dense<0.000000e+00> : tensor<64x32xf16, #blocked2>
    %c64_i32 = arith.constant 64 : i32
    %c128_i32 = arith.constant 128 : i32
    %c32_i32 = arith.constant 32 : i32
    %c0_i32 = arith.constant 0 : i32
    %cst_2 = arith.constant dense<128> : tensor<1x128xi32, #blocked1>
    %cst_3 = arith.constant dense<128> : tensor<1x128xi32, #blocked3>
    %cst_4 = arith.constant dense<128> : tensor<32x1xi32, #blocked1>
    %cst_5 = arith.constant dense<128> : tensor<1x32xi32, #blocked2>
    %cst_6 = arith.constant dense<64> : tensor<64x1xi32, #blocked2>
    %cst_7 = arith.constant dense<64> : tensor<64x1xi32, #blocked3>
    %cst_8 = arith.constant dense<128> : tensor<64x1xi32, #blocked2>
    %cst_9 = arith.constant dense<128> : tensor<64x1xi32, #blocked3>
    %0 = tt.get_program_id x : i32
    %1 = arith.muli %0, %c64_i32 : i32
    %2 = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 1, parent = #blocked2}>>
    %3 = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 1, parent = #blocked3}>>
    %4 = tt.splat %1 : i32 -> tensor<64xi32, #ttg.slice<{dim = 1, parent = #blocked2}>>
    %5 = tt.splat %1 : i32 -> tensor<64xi32, #ttg.slice<{dim = 1, parent = #blocked3}>>
    %6 = arith.addi %4, %2 : tensor<64xi32, #ttg.slice<{dim = 1, parent = #blocked2}>>
    %7 = arith.addi %5, %3 : tensor<64xi32, #ttg.slice<{dim = 1, parent = #blocked3}>>
    %8 = tt.get_program_id y : i32
    %9 = arith.muli %8, %c128_i32 : i32
    %10 = tt.make_range {end = 128 : i32, start = 0 : i32} : tensor<128xi32, #ttg.slice<{dim = 0, parent = #blocked1}>>
    %11 = tt.make_range {end = 128 : i32, start = 0 : i32} : tensor<128xi32, #ttg.slice<{dim = 0, parent = #blocked3}>>
    %12 = tt.splat %9 : i32 -> tensor<128xi32, #ttg.slice<{dim = 0, parent = #blocked1}>>
    %13 = tt.splat %9 : i32 -> tensor<128xi32, #ttg.slice<{dim = 0, parent = #blocked3}>>
    %14 = arith.addi %12, %10 : tensor<128xi32, #ttg.slice<{dim = 0, parent = #blocked1}>>
    %15 = arith.addi %13, %11 : tensor<128xi32, #ttg.slice<{dim = 0, parent = #blocked3}>>
    %16 = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked2}>>
    %17 = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked1}>>
    %18 = scf.for %arg4 = %c0_i32 to %c128_i32 step %c32_i32 iter_args(%arg5 = %cst) -> (tensor<64x128xf32, #blocked>)  : i32 {
      %33 = tt.splat %arg4 : i32 -> tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked2}>>
      %34 = tt.splat %arg4 : i32 -> tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked1}>>
      %35 = arith.addi %33, %16 : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked2}>>
      %36 = arith.addi %34, %17 : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked1}>>
      %37 = tt.expand_dims %6 {axis = 1 : i32} : tensor<64xi32, #ttg.slice<{dim = 1, parent = #blocked2}>> -> tensor<64x1xi32, #blocked2>
      %38 = arith.muli %37, %cst_8 : tensor<64x1xi32, #blocked2>
      %39 = tt.splat %arg0 : !tt.ptr<f16> -> tensor<64x1x!tt.ptr<f16>, #blocked2>
      %40 = tt.addptr %39, %38 : tensor<64x1x!tt.ptr<f16>, #blocked2>, tensor<64x1xi32, #blocked2>
      %41 = tt.expand_dims %35 {axis = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked2}>> -> tensor<1x32xi32, #blocked2>
      %42 = tt.broadcast %40 : tensor<64x1x!tt.ptr<f16>, #blocked2> -> tensor<64x32x!tt.ptr<f16>, #blocked2>
      %43 = tt.broadcast %41 : tensor<1x32xi32, #blocked2> -> tensor<64x32xi32, #blocked2>
      %44 = tt.addptr %42, %43 : tensor<64x32x!tt.ptr<f16>, #blocked2>, tensor<64x32xi32, #blocked2>
      %45 = arith.cmpi slt, %37, %cst_6 : tensor<64x1xi32, #blocked2>
      %46 = arith.cmpi slt, %41, %cst_5 : tensor<1x32xi32, #blocked2>
      %47 = tt.broadcast %45 : tensor<64x1xi1, #blocked2> -> tensor<64x32xi1, #blocked2>
      %48 = tt.broadcast %46 : tensor<1x32xi1, #blocked2> -> tensor<64x32xi1, #blocked2>
      %49 = arith.andi %47, %48 : tensor<64x32xi1, #blocked2>
      %50 = tt.load %44, %49, %cst_1 : tensor<64x32x!tt.ptr<f16>, #blocked2>
      %51 = tt.expand_dims %36 {axis = 1 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked1}>> -> tensor<32x1xi32, #blocked1>
      %52 = arith.muli %51, %cst_4 : tensor<32x1xi32, #blocked1>
      %53 = tt.splat %arg1 : !tt.ptr<f16> -> tensor<32x1x!tt.ptr<f16>, #blocked1>
      %54 = tt.addptr %53, %52 : tensor<32x1x!tt.ptr<f16>, #blocked1>, tensor<32x1xi32, #blocked1>
      %55 = tt.expand_dims %14 {axis = 0 : i32} : tensor<128xi32, #ttg.slice<{dim = 0, parent = #blocked1}>> -> tensor<1x128xi32, #blocked1>
      %56 = tt.broadcast %54 : tensor<32x1x!tt.ptr<f16>, #blocked1> -> tensor<32x128x!tt.ptr<f16>, #blocked1>
      %57 = tt.broadcast %55 : tensor<1x128xi32, #blocked1> -> tensor<32x128xi32, #blocked1>
      %58 = tt.addptr %56, %57 : tensor<32x128x!tt.ptr<f16>, #blocked1>, tensor<32x128xi32, #blocked1>
      %59 = arith.cmpi slt, %51, %cst_4 : tensor<32x1xi32, #blocked1>
      %60 = arith.cmpi slt, %55, %cst_2 : tensor<1x128xi32, #blocked1>
      %61 = tt.broadcast %59 : tensor<32x1xi1, #blocked1> -> tensor<32x128xi1, #blocked1>
      %62 = tt.broadcast %60 : tensor<1x128xi1, #blocked1> -> tensor<32x128xi1, #blocked1>
      %63 = arith.andi %61, %62 : tensor<32x128xi1, #blocked1>
      %64 = tt.load %58, %63, %cst_0 : tensor<32x128x!tt.ptr<f16>, #blocked1>
      %65 = ttg.convert_layout %50 : tensor<64x32xf16, #blocked2> -> tensor<64x32xf16, #ttg.dot_op<{opIdx = 0, parent = #blocked}>>
      %66 = ttg.convert_layout %64 : tensor<32x128xf16, #blocked1> -> tensor<32x128xf16, #ttg.dot_op<{opIdx = 1, parent = #blocked}>>
      %67 = ttg.convert_layout %arg5 : tensor<64x128xf32, #blocked> -> tensor<64x128xf32, #mma>
      %68 = ttg.convert_layout %65 : tensor<64x32xf16, #ttg.dot_op<{opIdx = 0, parent = #blocked}>> -> tensor<64x32xf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 2}>>
      %69 = ttg.convert_layout %66 : tensor<32x128xf16, #ttg.dot_op<{opIdx = 1, parent = #blocked}>> -> tensor<32x128xf16, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 2}>>
      %70 = tt.dot %68, %69, %67, inputPrecision = tf32 : tensor<64x32xf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 2}>> * tensor<32x128xf16, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 2}>> -> tensor<64x128xf32, #mma>
      %71 = ttg.convert_layout %70 : tensor<64x128xf32, #mma> -> tensor<64x128xf32, #blocked>
      scf.yield %71 : tensor<64x128xf32, #blocked>
    }
    %19 = tt.expand_dims %7 {axis = 1 : i32} : tensor<64xi32, #ttg.slice<{dim = 1, parent = #blocked3}>> -> tensor<64x1xi32, #blocked3>
    %20 = arith.muli %19, %cst_9 : tensor<64x1xi32, #blocked3>
    %21 = tt.splat %arg3 : !tt.ptr<f32> -> tensor<64x1x!tt.ptr<f32>, #blocked3>
    %22 = tt.addptr %21, %20 : tensor<64x1x!tt.ptr<f32>, #blocked3>, tensor<64x1xi32, #blocked3>
    %23 = tt.expand_dims %15 {axis = 0 : i32} : tensor<128xi32, #ttg.slice<{dim = 0, parent = #blocked3}>> -> tensor<1x128xi32, #blocked3>
    %24 = tt.broadcast %22 : tensor<64x1x!tt.ptr<f32>, #blocked3> -> tensor<64x128x!tt.ptr<f32>, #blocked3>
    %25 = tt.broadcast %23 : tensor<1x128xi32, #blocked3> -> tensor<64x128xi32, #blocked3>
    %26 = tt.addptr %24, %25 : tensor<64x128x!tt.ptr<f32>, #blocked3>, tensor<64x128xi32, #blocked3>
    %27 = arith.cmpi slt, %19, %cst_7 : tensor<64x1xi32, #blocked3>
    %28 = arith.cmpi slt, %23, %cst_3 : tensor<1x128xi32, #blocked3>
    %29 = tt.broadcast %27 : tensor<64x1xi1, #blocked3> -> tensor<64x128xi1, #blocked3>
    %30 = tt.broadcast %28 : tensor<1x128xi1, #blocked3> -> tensor<64x128xi1, #blocked3>
    %31 = arith.andi %29, %30 : tensor<64x128xi1, #blocked3>
    %32 = ttg.convert_layout %18 : tensor<64x128xf32, #blocked> -> tensor<64x128xf32, #blocked3>
    tt.store %26, %32, %31 : tensor<64x128x!tt.ptr<f32>, #blocked3>
    tt.return
  }
}

