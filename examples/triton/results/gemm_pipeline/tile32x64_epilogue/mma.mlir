#blocked = #ttg.blocked<{sizePerThread = [4, 4], threadsPerWarp = [2, 16], warpsPerCTA = [4, 1], order = [1, 0]}>
#blocked1 = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [4, 8], warpsPerCTA = [4, 1], order = [1, 0]}>
#blocked2 = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [8, 4], warpsPerCTA = [4, 1], order = [1, 0]}>
#blocked3 = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [2, 16], warpsPerCTA = [4, 1], order = [1, 0]}>
#mma = #ttg.nvidia_mma<{versionMajor = 2, versionMinor = 0, warpsPerCTA = [1, 4], instrShape = [16, 8]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:89", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @matmul(%arg0: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %arg1: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %arg2: !tt.ptr<f32> {tt.divisibility = 16 : i32}, %arg3: !tt.ptr<f32> {tt.divisibility = 16 : i32}) attributes {noinline = false} {
    %cst = arith.constant dense<0.000000e+00> : tensor<32x64xf32, #blocked>
    %c0_i32 = arith.constant 0 : i32
    %c128_i32 = arith.constant 128 : i32
    %cst_0 = arith.constant dense<0.000000e+00> : tensor<32x64xf16, #blocked1>
    %cst_1 = arith.constant dense<0.000000e+00> : tensor<32x32xf16, #blocked2>
    %c32_i32 = arith.constant 32 : i32
    %c64_i32 = arith.constant 64 : i32
    %cst_2 = arith.constant dense<0.000000e+00> : tensor<64xf32, #ttg.slice<{dim = 0, parent = #blocked}>>
    %cst_3 = arith.constant dense<128> : tensor<64xi32, #ttg.slice<{dim = 0, parent = #blocked}>>
    %cst_4 = arith.constant dense<128> : tensor<1x64xi32, #blocked1>
    %cst_5 = arith.constant dense<128> : tensor<1x64xi32, #blocked3>
    %cst_6 = arith.constant dense<128> : tensor<1x32xi32, #blocked2>
    %cst_7 = arith.constant dense<64> : tensor<32x1xi32, #blocked2>
    %cst_8 = arith.constant dense<64> : tensor<32x1xi32, #blocked3>
    %cst_9 = arith.constant dense<128> : tensor<32x1xi32, #blocked2>
    %cst_10 = arith.constant dense<128> : tensor<32x1xi32, #blocked1>
    %cst_11 = arith.constant dense<128> : tensor<32x1xi32, #blocked3>
    %0 = tt.get_program_id x : i32
    %1 = arith.muli %0, %c32_i32 : i32
    %2 = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked2}>>
    %3 = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked2}>>
    %4 = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked1}>>
    %5 = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked3}>>
    %6 = tt.splat %1 : i32 -> tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked2}>>
    %7 = tt.splat %1 : i32 -> tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked3}>>
    %8 = arith.addi %6, %2 : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked2}>>
    %9 = arith.addi %7, %5 : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked3}>>
    %10 = tt.get_program_id y : i32
    %11 = arith.muli %10, %c64_i32 : i32
    %12 = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 0, parent = #blocked1}>>
    %13 = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 0, parent = #blocked}>>
    %14 = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 0, parent = #blocked3}>>
    %15 = tt.splat %11 : i32 -> tensor<64xi32, #ttg.slice<{dim = 0, parent = #blocked1}>>
    %16 = tt.splat %11 : i32 -> tensor<64xi32, #ttg.slice<{dim = 0, parent = #blocked}>>
    %17 = tt.splat %11 : i32 -> tensor<64xi32, #ttg.slice<{dim = 0, parent = #blocked3}>>
    %18 = arith.addi %15, %12 : tensor<64xi32, #ttg.slice<{dim = 0, parent = #blocked1}>>
    %19 = arith.addi %16, %13 : tensor<64xi32, #ttg.slice<{dim = 0, parent = #blocked}>>
    %20 = arith.addi %17, %14 : tensor<64xi32, #ttg.slice<{dim = 0, parent = #blocked3}>>
    %21 = scf.for %arg4 = %c0_i32 to %c128_i32 step %c32_i32 iter_args(%arg5 = %cst) -> (tensor<32x64xf32, #blocked>)  : i32 {
      %44 = tt.splat %arg4 : i32 -> tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked2}>>
      %45 = tt.splat %arg4 : i32 -> tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked1}>>
      %46 = arith.addi %44, %3 : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked2}>>
      %47 = arith.addi %45, %4 : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked1}>>
      %48 = tt.expand_dims %8 {axis = 1 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked2}>> -> tensor<32x1xi32, #blocked2>
      %49 = arith.muli %48, %cst_9 : tensor<32x1xi32, #blocked2>
      %50 = tt.splat %arg0 : !tt.ptr<f16> -> tensor<32x1x!tt.ptr<f16>, #blocked2>
      %51 = tt.addptr %50, %49 : tensor<32x1x!tt.ptr<f16>, #blocked2>, tensor<32x1xi32, #blocked2>
      %52 = tt.expand_dims %46 {axis = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked2}>> -> tensor<1x32xi32, #blocked2>
      %53 = tt.broadcast %51 : tensor<32x1x!tt.ptr<f16>, #blocked2> -> tensor<32x32x!tt.ptr<f16>, #blocked2>
      %54 = tt.broadcast %52 : tensor<1x32xi32, #blocked2> -> tensor<32x32xi32, #blocked2>
      %55 = tt.addptr %53, %54 : tensor<32x32x!tt.ptr<f16>, #blocked2>, tensor<32x32xi32, #blocked2>
      %56 = arith.cmpi slt, %48, %cst_7 : tensor<32x1xi32, #blocked2>
      %57 = arith.cmpi slt, %52, %cst_6 : tensor<1x32xi32, #blocked2>
      %58 = tt.broadcast %56 : tensor<32x1xi1, #blocked2> -> tensor<32x32xi1, #blocked2>
      %59 = tt.broadcast %57 : tensor<1x32xi1, #blocked2> -> tensor<32x32xi1, #blocked2>
      %60 = arith.andi %58, %59 : tensor<32x32xi1, #blocked2>
      %61 = tt.load %55, %60, %cst_1 : tensor<32x32x!tt.ptr<f16>, #blocked2>
      %62 = tt.expand_dims %47 {axis = 1 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked1}>> -> tensor<32x1xi32, #blocked1>
      %63 = arith.muli %62, %cst_10 : tensor<32x1xi32, #blocked1>
      %64 = tt.splat %arg1 : !tt.ptr<f16> -> tensor<32x1x!tt.ptr<f16>, #blocked1>
      %65 = tt.addptr %64, %63 : tensor<32x1x!tt.ptr<f16>, #blocked1>, tensor<32x1xi32, #blocked1>
      %66 = tt.expand_dims %18 {axis = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 0, parent = #blocked1}>> -> tensor<1x64xi32, #blocked1>
      %67 = tt.broadcast %65 : tensor<32x1x!tt.ptr<f16>, #blocked1> -> tensor<32x64x!tt.ptr<f16>, #blocked1>
      %68 = tt.broadcast %66 : tensor<1x64xi32, #blocked1> -> tensor<32x64xi32, #blocked1>
      %69 = tt.addptr %67, %68 : tensor<32x64x!tt.ptr<f16>, #blocked1>, tensor<32x64xi32, #blocked1>
      %70 = arith.cmpi slt, %62, %cst_10 : tensor<32x1xi32, #blocked1>
      %71 = arith.cmpi slt, %66, %cst_4 : tensor<1x64xi32, #blocked1>
      %72 = tt.broadcast %70 : tensor<32x1xi1, #blocked1> -> tensor<32x64xi1, #blocked1>
      %73 = tt.broadcast %71 : tensor<1x64xi1, #blocked1> -> tensor<32x64xi1, #blocked1>
      %74 = arith.andi %72, %73 : tensor<32x64xi1, #blocked1>
      %75 = tt.load %69, %74, %cst_0 : tensor<32x64x!tt.ptr<f16>, #blocked1>
      %76 = ttg.convert_layout %61 : tensor<32x32xf16, #blocked2> -> tensor<32x32xf16, #ttg.dot_op<{opIdx = 0, parent = #blocked}>>
      %77 = ttg.convert_layout %75 : tensor<32x64xf16, #blocked1> -> tensor<32x64xf16, #ttg.dot_op<{opIdx = 1, parent = #blocked}>>
      %78 = ttg.convert_layout %arg5 : tensor<32x64xf32, #blocked> -> tensor<32x64xf32, #mma>
      %79 = ttg.convert_layout %76 : tensor<32x32xf16, #ttg.dot_op<{opIdx = 0, parent = #blocked}>> -> tensor<32x32xf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 2}>>
      %80 = ttg.convert_layout %77 : tensor<32x64xf16, #ttg.dot_op<{opIdx = 1, parent = #blocked}>> -> tensor<32x64xf16, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 2}>>
      %81 = tt.dot %79, %80, %78, inputPrecision = tf32 : tensor<32x32xf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 2}>> * tensor<32x64xf16, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 2}>> -> tensor<32x64xf32, #mma>
      %82 = ttg.convert_layout %81 : tensor<32x64xf32, #mma> -> tensor<32x64xf32, #blocked>
      scf.yield %82 : tensor<32x64xf32, #blocked>
    }
    %22 = tt.splat %arg2 : !tt.ptr<f32> -> tensor<64x!tt.ptr<f32>, #ttg.slice<{dim = 0, parent = #blocked}>>
    %23 = tt.addptr %22, %19 : tensor<64x!tt.ptr<f32>, #ttg.slice<{dim = 0, parent = #blocked}>>, tensor<64xi32, #ttg.slice<{dim = 0, parent = #blocked}>>
    %24 = arith.cmpi slt, %19, %cst_3 : tensor<64xi32, #ttg.slice<{dim = 0, parent = #blocked}>>
    %25 = tt.load %23, %24, %cst_2 : tensor<64x!tt.ptr<f32>, #ttg.slice<{dim = 0, parent = #blocked}>>
    %26 = tt.expand_dims %25 {axis = 0 : i32} : tensor<64xf32, #ttg.slice<{dim = 0, parent = #blocked}>> -> tensor<1x64xf32, #blocked>
    %27 = tt.broadcast %26 : tensor<1x64xf32, #blocked> -> tensor<32x64xf32, #blocked>
    %28 = arith.addf %21, %27 : tensor<32x64xf32, #blocked>
    %29 = arith.maxnumf %28, %cst : tensor<32x64xf32, #blocked>
    %30 = tt.expand_dims %9 {axis = 1 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked3}>> -> tensor<32x1xi32, #blocked3>
    %31 = arith.muli %30, %cst_11 : tensor<32x1xi32, #blocked3>
    %32 = tt.splat %arg3 : !tt.ptr<f32> -> tensor<32x1x!tt.ptr<f32>, #blocked3>
    %33 = tt.addptr %32, %31 : tensor<32x1x!tt.ptr<f32>, #blocked3>, tensor<32x1xi32, #blocked3>
    %34 = tt.expand_dims %20 {axis = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 0, parent = #blocked3}>> -> tensor<1x64xi32, #blocked3>
    %35 = tt.broadcast %33 : tensor<32x1x!tt.ptr<f32>, #blocked3> -> tensor<32x64x!tt.ptr<f32>, #blocked3>
    %36 = tt.broadcast %34 : tensor<1x64xi32, #blocked3> -> tensor<32x64xi32, #blocked3>
    %37 = tt.addptr %35, %36 : tensor<32x64x!tt.ptr<f32>, #blocked3>, tensor<32x64xi32, #blocked3>
    %38 = arith.cmpi slt, %30, %cst_8 : tensor<32x1xi32, #blocked3>
    %39 = arith.cmpi slt, %34, %cst_5 : tensor<1x64xi32, #blocked3>
    %40 = tt.broadcast %38 : tensor<32x1xi1, #blocked3> -> tensor<32x64xi1, #blocked3>
    %41 = tt.broadcast %39 : tensor<1x64xi1, #blocked3> -> tensor<32x64xi1, #blocked3>
    %42 = arith.andi %40, %41 : tensor<32x64xi1, #blocked3>
    %43 = ttg.convert_layout %29 : tensor<32x64xf32, #blocked> -> tensor<32x64xf32, #blocked3>
    tt.store %37, %43, %42 : tensor<32x64x!tt.ptr<f32>, #blocked3>
    tt.return
  }
}

