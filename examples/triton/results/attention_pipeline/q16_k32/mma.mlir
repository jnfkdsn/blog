#blocked = #ttg.blocked<{sizePerThread = [2, 2], threadsPerWarp = [2, 16], warpsPerCTA = [4, 1], order = [1, 0]}>
#blocked1 = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [8, 4], warpsPerCTA = [4, 1], order = [1, 0]}>
#blocked2 = #ttg.blocked<{sizePerThread = [8, 1], threadsPerWarp = [4, 8], warpsPerCTA = [1, 4], order = [0, 1]}>
#blocked3 = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [4, 8], warpsPerCTA = [4, 1], order = [1, 0]}>
#mma = #ttg.nvidia_mma<{versionMajor = 2, versionMinor = 0, warpsPerCTA = [1, 4], instrShape = [16, 8]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:89", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @attention(%arg0: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %arg1: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %arg2: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %arg3: !tt.ptr<f32> {tt.divisibility = 16 : i32}) attributes {noinline = false} {
    %cst = arith.constant dense<0xFF800000> : tensor<16xf32, #ttg.slice<{dim = 1, parent = #blocked}>>
    %cst_0 = arith.constant dense<0.000000e+00> : tensor<16xf32, #ttg.slice<{dim = 1, parent = #blocked}>>
    %cst_1 = arith.constant dense<0.000000e+00> : tensor<16x32xf32, #blocked>
    %cst_2 = arith.constant dense<0.255034864> : tensor<16x32xf32, #blocked>
    %cst_3 = arith.constant dense<0xFF800000> : tensor<16x32xf32, #blocked>
    %c0_i32 = arith.constant 0 : i32
    %c128_i32 = arith.constant 128 : i32
    %c32_i32 = arith.constant 32 : i32
    %cst_4 = arith.constant dense<0.000000e+00> : tensor<32x32xf16, #blocked1>
    %cst_5 = arith.constant dense<0.000000e+00> : tensor<32x32xf16, #blocked2>
    %cst_6 = arith.constant dense<0.000000e+00> : tensor<16x32xf16, #blocked3>
    %c16_i32 = arith.constant 16 : i32
    %cst_7 = arith.constant dense<32> : tensor<16x1xi32, #blocked3>
    %cst_8 = arith.constant dense<128> : tensor<16x1xi32, #blocked3>
    %cst_9 = arith.constant dense<32> : tensor<1x32xi32, #blocked2>
    %cst_10 = arith.constant dense<128> : tensor<1x32xi32, #blocked2>
    %cst_11 = arith.constant dense<128> : tensor<1x32xi32, #blocked>
    %cst_12 = arith.constant dense<128> : tensor<32x1xi32, #blocked1>
    %cst_13 = arith.constant dense<32> : tensor<32x1xi32, #blocked1>
    %0 = tt.get_program_id x : i32
    %1 = arith.muli %0, %c16_i32 : i32
    %2 = tt.make_range {end = 16 : i32, start = 0 : i32} : tensor<16xi32, #ttg.slice<{dim = 1, parent = #blocked3}>>
    %3 = tt.make_range {end = 16 : i32, start = 0 : i32} : tensor<16xi32, #ttg.slice<{dim = 1, parent = #blocked3}>>
    %4 = tt.splat %1 : i32 -> tensor<16xi32, #ttg.slice<{dim = 1, parent = #blocked3}>>
    %5 = tt.splat %1 : i32 -> tensor<16xi32, #ttg.slice<{dim = 1, parent = #blocked3}>>
    %6 = arith.addi %4, %2 : tensor<16xi32, #ttg.slice<{dim = 1, parent = #blocked3}>>
    %7 = arith.addi %5, %3 : tensor<16xi32, #ttg.slice<{dim = 1, parent = #blocked3}>>
    %8 = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked2}>>
    %9 = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked}>>
    %10 = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked1}>>
    %11 = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked1}>>
    %12 = tt.expand_dims %6 {axis = 1 : i32} : tensor<16xi32, #ttg.slice<{dim = 1, parent = #blocked3}>> -> tensor<16x1xi32, #blocked3>
    %13 = tt.expand_dims %7 {axis = 1 : i32} : tensor<16xi32, #ttg.slice<{dim = 1, parent = #blocked3}>> -> tensor<16x1xi32, #blocked3>
    %14 = arith.muli %12, %cst_7 : tensor<16x1xi32, #blocked3>
    %15 = tt.splat %arg0 : !tt.ptr<f16> -> tensor<16x1x!tt.ptr<f16>, #blocked3>
    %16 = tt.addptr %15, %14 : tensor<16x1x!tt.ptr<f16>, #blocked3>, tensor<16x1xi32, #blocked3>
    %17 = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked3}>>
    %18 = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked1}>>
    %19 = tt.expand_dims %17 {axis = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked3}>> -> tensor<1x32xi32, #blocked3>
    %20 = tt.expand_dims %18 {axis = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked1}>> -> tensor<1x32xi32, #blocked1>
    %21 = tt.broadcast %16 : tensor<16x1x!tt.ptr<f16>, #blocked3> -> tensor<16x32x!tt.ptr<f16>, #blocked3>
    %22 = tt.broadcast %19 : tensor<1x32xi32, #blocked3> -> tensor<16x32xi32, #blocked3>
    %23 = tt.addptr %21, %22 : tensor<16x32x!tt.ptr<f16>, #blocked3>, tensor<16x32xi32, #blocked3>
    %24 = arith.cmpi slt, %13, %cst_8 : tensor<16x1xi32, #blocked3>
    %25 = tt.broadcast %24 : tensor<16x1xi1, #blocked3> -> tensor<16x32xi1, #blocked3>
    %26 = tt.load %23, %25, %cst_6 : tensor<16x32x!tt.ptr<f16>, #blocked3>
    %27:3 = scf.for %arg4 = %c0_i32 to %c128_i32 step %c32_i32 iter_args(%arg5 = %cst, %arg6 = %cst_0, %arg7 = %cst_1) -> (tensor<16xf32, #ttg.slice<{dim = 1, parent = #blocked}>>, tensor<16xf32, #ttg.slice<{dim = 1, parent = #blocked}>>, tensor<16x32xf32, #blocked>)  : i32 {
      %36 = tt.splat %arg4 : i32 -> tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked2}>>
      %37 = tt.splat %arg4 : i32 -> tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked}>>
      %38 = tt.splat %arg4 : i32 -> tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked1}>>
      %39 = tt.splat %arg4 : i32 -> tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked1}>>
      %40 = arith.addi %36, %8 : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked2}>>
      %41 = arith.addi %37, %9 : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked}>>
      %42 = arith.addi %38, %10 : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked1}>>
      %43 = arith.addi %39, %11 : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked1}>>
      %44 = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked2}>>
      %45 = tt.expand_dims %44 {axis = 1 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked2}>> -> tensor<32x1xi32, #blocked2>
      %46 = tt.splat %arg1 : !tt.ptr<f16> -> tensor<32x1x!tt.ptr<f16>, #blocked2>
      %47 = tt.addptr %46, %45 : tensor<32x1x!tt.ptr<f16>, #blocked2>, tensor<32x1xi32, #blocked2>
      %48 = tt.expand_dims %40 {axis = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked2}>> -> tensor<1x32xi32, #blocked2>
      %49 = tt.expand_dims %41 {axis = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked}>> -> tensor<1x32xi32, #blocked>
      %50 = arith.muli %48, %cst_9 : tensor<1x32xi32, #blocked2>
      %51 = tt.broadcast %47 : tensor<32x1x!tt.ptr<f16>, #blocked2> -> tensor<32x32x!tt.ptr<f16>, #blocked2>
      %52 = tt.broadcast %50 : tensor<1x32xi32, #blocked2> -> tensor<32x32xi32, #blocked2>
      %53 = tt.addptr %51, %52 : tensor<32x32x!tt.ptr<f16>, #blocked2>, tensor<32x32xi32, #blocked2>
      %54 = arith.cmpi slt, %48, %cst_10 : tensor<1x32xi32, #blocked2>
      %55 = arith.cmpi slt, %49, %cst_11 : tensor<1x32xi32, #blocked>
      %56 = tt.broadcast %54 : tensor<1x32xi1, #blocked2> -> tensor<32x32xi1, #blocked2>
      %57 = tt.load %53, %56, %cst_5 : tensor<32x32x!tt.ptr<f16>, #blocked2>
      %58 = ttg.convert_layout %26 : tensor<16x32xf16, #blocked3> -> tensor<16x32xf16, #ttg.dot_op<{opIdx = 0, parent = #blocked}>>
      %59 = ttg.convert_layout %57 : tensor<32x32xf16, #blocked2> -> tensor<32x32xf16, #ttg.dot_op<{opIdx = 1, parent = #blocked}>>
      %60 = ttg.convert_layout %cst_1 : tensor<16x32xf32, #blocked> -> tensor<16x32xf32, #mma>
      %61 = ttg.convert_layout %58 : tensor<16x32xf16, #ttg.dot_op<{opIdx = 0, parent = #blocked}>> -> tensor<16x32xf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 2}>>
      %62 = ttg.convert_layout %59 : tensor<32x32xf16, #ttg.dot_op<{opIdx = 1, parent = #blocked}>> -> tensor<32x32xf16, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 2}>>
      %63 = tt.dot %61, %62, %60, inputPrecision = tf32 : tensor<16x32xf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 2}>> * tensor<32x32xf16, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 2}>> -> tensor<16x32xf32, #mma>
      %64 = ttg.convert_layout %63 : tensor<16x32xf32, #mma> -> tensor<16x32xf32, #blocked>
      %65 = arith.mulf %64, %cst_2 : tensor<16x32xf32, #blocked>
      %66 = tt.broadcast %55 : tensor<1x32xi1, #blocked> -> tensor<16x32xi1, #blocked>
      %67 = arith.select %66, %65, %cst_3 : tensor<16x32xi1, #blocked>, tensor<16x32xf32, #blocked>
      %68 = "tt.reduce"(%67) <{axis = 1 : i32}> ({
      ^bb0(%arg8: f32, %arg9: f32):
        %101 = arith.maxnumf %arg8, %arg9 : f32
        tt.reduce.return %101 : f32
      }) : (tensor<16x32xf32, #blocked>) -> tensor<16xf32, #ttg.slice<{dim = 1, parent = #blocked}>>
      %69 = arith.maxnumf %arg5, %68 : tensor<16xf32, #ttg.slice<{dim = 1, parent = #blocked}>>
      %70 = arith.subf %arg5, %69 : tensor<16xf32, #ttg.slice<{dim = 1, parent = #blocked}>>
      %71 = math.exp2 %70 : tensor<16xf32, #ttg.slice<{dim = 1, parent = #blocked}>>
      %72 = tt.expand_dims %69 {axis = 1 : i32} : tensor<16xf32, #ttg.slice<{dim = 1, parent = #blocked}>> -> tensor<16x1xf32, #blocked>
      %73 = tt.broadcast %72 : tensor<16x1xf32, #blocked> -> tensor<16x32xf32, #blocked>
      %74 = arith.subf %67, %73 : tensor<16x32xf32, #blocked>
      %75 = math.exp2 %74 : tensor<16x32xf32, #blocked>
      %76 = tt.expand_dims %42 {axis = 1 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked1}>> -> tensor<32x1xi32, #blocked1>
      %77 = tt.expand_dims %43 {axis = 1 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked1}>> -> tensor<32x1xi32, #blocked1>
      %78 = arith.muli %76, %cst_13 : tensor<32x1xi32, #blocked1>
      %79 = tt.splat %arg2 : !tt.ptr<f16> -> tensor<32x1x!tt.ptr<f16>, #blocked1>
      %80 = tt.addptr %79, %78 : tensor<32x1x!tt.ptr<f16>, #blocked1>, tensor<32x1xi32, #blocked1>
      %81 = tt.broadcast %80 : tensor<32x1x!tt.ptr<f16>, #blocked1> -> tensor<32x32x!tt.ptr<f16>, #blocked1>
      %82 = tt.broadcast %20 : tensor<1x32xi32, #blocked1> -> tensor<32x32xi32, #blocked1>
      %83 = tt.addptr %81, %82 : tensor<32x32x!tt.ptr<f16>, #blocked1>, tensor<32x32xi32, #blocked1>
      %84 = arith.cmpi slt, %77, %cst_12 : tensor<32x1xi32, #blocked1>
      %85 = tt.broadcast %84 : tensor<32x1xi1, #blocked1> -> tensor<32x32xi1, #blocked1>
      %86 = tt.load %83, %85, %cst_4 : tensor<32x32x!tt.ptr<f16>, #blocked1>
      %87 = tt.expand_dims %71 {axis = 1 : i32} : tensor<16xf32, #ttg.slice<{dim = 1, parent = #blocked}>> -> tensor<16x1xf32, #blocked>
      %88 = tt.broadcast %87 : tensor<16x1xf32, #blocked> -> tensor<16x32xf32, #blocked>
      %89 = arith.mulf %arg7, %88 : tensor<16x32xf32, #blocked>
      %90 = arith.truncf %75 : tensor<16x32xf32, #blocked> to tensor<16x32xf16, #blocked>
      %91 = ttg.convert_layout %90 : tensor<16x32xf16, #blocked> -> tensor<16x32xf16, #ttg.dot_op<{opIdx = 0, parent = #blocked}>>
      %92 = ttg.convert_layout %86 : tensor<32x32xf16, #blocked1> -> tensor<32x32xf16, #ttg.dot_op<{opIdx = 1, parent = #blocked}>>
      %93 = ttg.convert_layout %89 : tensor<16x32xf32, #blocked> -> tensor<16x32xf32, #mma>
      %94 = ttg.convert_layout %91 : tensor<16x32xf16, #ttg.dot_op<{opIdx = 0, parent = #blocked}>> -> tensor<16x32xf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 2}>>
      %95 = ttg.convert_layout %92 : tensor<32x32xf16, #ttg.dot_op<{opIdx = 1, parent = #blocked}>> -> tensor<32x32xf16, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 2}>>
      %96 = tt.dot %94, %95, %93, inputPrecision = tf32 : tensor<16x32xf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 2}>> * tensor<32x32xf16, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 2}>> -> tensor<16x32xf32, #mma>
      %97 = ttg.convert_layout %96 : tensor<16x32xf32, #mma> -> tensor<16x32xf32, #blocked>
      %98 = arith.mulf %arg6, %71 : tensor<16xf32, #ttg.slice<{dim = 1, parent = #blocked}>>
      %99 = "tt.reduce"(%75) <{axis = 1 : i32}> ({
      ^bb0(%arg8: f32, %arg9: f32):
        %101 = arith.addf %arg8, %arg9 : f32
        tt.reduce.return %101 : f32
      }) : (tensor<16x32xf32, #blocked>) -> tensor<16xf32, #ttg.slice<{dim = 1, parent = #blocked}>>
      %100 = arith.addf %98, %99 : tensor<16xf32, #ttg.slice<{dim = 1, parent = #blocked}>>
      scf.yield %69, %100, %97 : tensor<16xf32, #ttg.slice<{dim = 1, parent = #blocked}>>, tensor<16xf32, #ttg.slice<{dim = 1, parent = #blocked}>>, tensor<16x32xf32, #blocked>
    }
    %28 = tt.expand_dims %27#1 {axis = 1 : i32} : tensor<16xf32, #ttg.slice<{dim = 1, parent = #blocked}>> -> tensor<16x1xf32, #blocked>
    %29 = tt.broadcast %28 : tensor<16x1xf32, #blocked> -> tensor<16x32xf32, #blocked>
    %30 = arith.divf %27#2, %29 : tensor<16x32xf32, #blocked>
    %31 = tt.splat %arg3 : !tt.ptr<f32> -> tensor<16x1x!tt.ptr<f32>, #blocked3>
    %32 = tt.addptr %31, %14 : tensor<16x1x!tt.ptr<f32>, #blocked3>, tensor<16x1xi32, #blocked3>
    %33 = tt.broadcast %32 : tensor<16x1x!tt.ptr<f32>, #blocked3> -> tensor<16x32x!tt.ptr<f32>, #blocked3>
    %34 = tt.addptr %33, %22 : tensor<16x32x!tt.ptr<f32>, #blocked3>, tensor<16x32xi32, #blocked3>
    %35 = ttg.convert_layout %30 : tensor<16x32xf32, #blocked> -> tensor<16x32xf32, #blocked3>
    tt.store %34, %35, %25 : tensor<16x32x!tt.ptr<f32>, #blocked3>
    tt.return
  }
}

