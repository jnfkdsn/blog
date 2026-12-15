#blocked = #ttg.blocked<{sizePerThread = [8, 1], threadsPerWarp = [4, 8], warpsPerCTA = [1, 4], order = [0, 1]}>
#blocked1 = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [8, 4], warpsPerCTA = [4, 1], order = [1, 0]}>
#blocked2 = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [4, 8], warpsPerCTA = [4, 1], order = [1, 0]}>
#mma = #ttg.nvidia_mma<{versionMajor = 2, versionMinor = 0, warpsPerCTA = [4, 1], instrShape = [16, 8]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:89", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @attention(%arg0: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %arg1: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %arg2: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %arg3: !tt.ptr<f32> {tt.divisibility = 16 : i32}) attributes {noinline = false} {
    %cst = arith.constant dense<0xFF800000> : tensor<32x32xf32, #mma>
    %cst_0 = arith.constant dense<0.255034864> : tensor<32x32xf32, #mma>
    %cst_1 = arith.constant dense<0.000000e+00> : tensor<32x32xf32, #mma>
    %cst_2 = arith.constant dense<0.000000e+00> : tensor<32xf32, #ttg.slice<{dim = 1, parent = #mma}>>
    %cst_3 = arith.constant dense<0xFF800000> : tensor<32xf32, #ttg.slice<{dim = 1, parent = #mma}>>
    %c0_i32 = arith.constant 0 : i32
    %c128_i32 = arith.constant 128 : i32
    %cst_4 = arith.constant dense<0.000000e+00> : tensor<32x32xf16, #blocked>
    %cst_5 = arith.constant dense<0.000000e+00> : tensor<32x32xf16, #blocked1>
    %c32_i32 = arith.constant 32 : i32
    %cst_6 = arith.constant dense<32> : tensor<32x1xi32, #blocked1>
    %cst_7 = arith.constant dense<32> : tensor<32x1xi32, #blocked2>
    %cst_8 = arith.constant dense<128> : tensor<32x1xi32, #blocked1>
    %cst_9 = arith.constant dense<128> : tensor<32x1xi32, #blocked2>
    %cst_10 = arith.constant dense<32> : tensor<1x32xi32, #blocked>
    %cst_11 = arith.constant dense<128> : tensor<1x32xi32, #blocked>
    %cst_12 = arith.constant dense<128> : tensor<1x32xi32, #mma>
    %0 = tt.get_program_id x : i32
    %1 = arith.muli %0, %c32_i32 : i32
    %2 = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked1}>>
    %3 = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked2}>>
    %4 = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #mma}>>
    %5 = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked}>>
    %6 = tt.splat %1 : i32 -> tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked1}>>
    %7 = tt.splat %1 : i32 -> tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked2}>>
    %8 = arith.addi %6, %2 : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked1}>>
    %9 = arith.addi %7, %3 : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked2}>>
    %10 = tt.expand_dims %8 {axis = 1 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked1}>> -> tensor<32x1xi32, #blocked1>
    %11 = tt.expand_dims %9 {axis = 1 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked2}>> -> tensor<32x1xi32, #blocked2>
    %12 = arith.muli %10, %cst_6 : tensor<32x1xi32, #blocked1>
    %13 = arith.muli %11, %cst_7 : tensor<32x1xi32, #blocked2>
    %14 = tt.splat %arg0 : !tt.ptr<f16> -> tensor<32x1x!tt.ptr<f16>, #blocked1>
    %15 = tt.addptr %14, %12 : tensor<32x1x!tt.ptr<f16>, #blocked1>, tensor<32x1xi32, #blocked1>
    %16 = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked1}>>
    %17 = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked2}>>
    %18 = tt.expand_dims %16 {axis = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked1}>> -> tensor<1x32xi32, #blocked1>
    %19 = tt.expand_dims %17 {axis = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked2}>> -> tensor<1x32xi32, #blocked2>
    %20 = tt.broadcast %15 : tensor<32x1x!tt.ptr<f16>, #blocked1> -> tensor<32x32x!tt.ptr<f16>, #blocked1>
    %21 = tt.broadcast %18 : tensor<1x32xi32, #blocked1> -> tensor<32x32xi32, #blocked1>
    %22 = tt.broadcast %19 : tensor<1x32xi32, #blocked2> -> tensor<32x32xi32, #blocked2>
    %23 = tt.addptr %20, %21 : tensor<32x32x!tt.ptr<f16>, #blocked1>, tensor<32x32xi32, #blocked1>
    %24 = arith.cmpi slt, %10, %cst_8 : tensor<32x1xi32, #blocked1>
    %25 = arith.cmpi slt, %11, %cst_9 : tensor<32x1xi32, #blocked2>
    %26 = tt.broadcast %24 : tensor<32x1xi1, #blocked1> -> tensor<32x32xi1, #blocked1>
    %27 = tt.broadcast %25 : tensor<32x1xi1, #blocked2> -> tensor<32x32xi1, #blocked2>
    %28 = tt.load %23, %26, %cst_5 : tensor<32x32x!tt.ptr<f16>, #blocked1>
    %29 = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked}>>
    %30 = tt.expand_dims %29 {axis = 1 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked}>> -> tensor<32x1xi32, #blocked>
    %31 = tt.splat %arg1 : !tt.ptr<f16> -> tensor<32x1x!tt.ptr<f16>, #blocked>
    %32 = tt.addptr %31, %30 : tensor<32x1x!tt.ptr<f16>, #blocked>, tensor<32x1xi32, #blocked>
    %33 = tt.broadcast %32 : tensor<32x1x!tt.ptr<f16>, #blocked> -> tensor<32x32x!tt.ptr<f16>, #blocked>
    %34 = ttg.convert_layout %28 : tensor<32x32xf16, #blocked1> -> tensor<32x32xf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 2}>>
    %35 = tt.splat %arg2 : !tt.ptr<f16> -> tensor<32x1x!tt.ptr<f16>, #blocked1>
    %36:3 = scf.for %arg4 = %c0_i32 to %c128_i32 step %c32_i32 iter_args(%arg5 = %cst_3, %arg6 = %cst_2, %arg7 = %cst_1) -> (tensor<32xf32, #ttg.slice<{dim = 1, parent = #mma}>>, tensor<32xf32, #ttg.slice<{dim = 1, parent = #mma}>>, tensor<32x32xf32, #mma>)  : i32 {
      %45 = tt.splat %arg4 {loop.cluster = 0 : i32, loop.stage = 2 : i32} : i32 -> tensor<32xi32, #ttg.slice<{dim = 0, parent = #mma}>>
      %46 = tt.splat %arg4 {loop.cluster = 2 : i32, loop.stage = 0 : i32} : i32 -> tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked}>>
      %47 = tt.splat %arg4 {loop.cluster = 2 : i32, loop.stage = 0 : i32} : i32 -> tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked1}>>
      %48 = arith.addi %45, %4 {loop.cluster = 0 : i32, loop.stage = 2 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #mma}>>
      %49 = arith.addi %46, %5 {loop.cluster = 2 : i32, loop.stage = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked}>>
      %50 = arith.addi %47, %2 {loop.cluster = 2 : i32, loop.stage = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked1}>>
      %51 = tt.expand_dims %48 {axis = 0 : i32, loop.cluster = 0 : i32, loop.stage = 2 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #mma}>> -> tensor<1x32xi32, #mma>
      %52 = tt.expand_dims %49 {axis = 0 : i32, loop.cluster = 2 : i32, loop.stage = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked}>> -> tensor<1x32xi32, #blocked>
      %53 = arith.muli %52, %cst_10 {loop.cluster = 2 : i32, loop.stage = 0 : i32} : tensor<1x32xi32, #blocked>
      %54 = tt.broadcast %53 {loop.cluster = 2 : i32, loop.stage = 0 : i32} : tensor<1x32xi32, #blocked> -> tensor<32x32xi32, #blocked>
      %55 = tt.addptr %33, %54 {loop.cluster = 2 : i32, loop.stage = 0 : i32} : tensor<32x32x!tt.ptr<f16>, #blocked>, tensor<32x32xi32, #blocked>
      %56 = arith.cmpi slt, %51, %cst_12 {loop.cluster = 0 : i32, loop.stage = 2 : i32} : tensor<1x32xi32, #mma>
      %57 = arith.cmpi slt, %52, %cst_11 {loop.cluster = 2 : i32, loop.stage = 0 : i32} : tensor<1x32xi32, #blocked>
      %58 = tt.broadcast %56 {loop.cluster = 0 : i32, loop.stage = 2 : i32} : tensor<1x32xi1, #mma> -> tensor<32x32xi1, #mma>
      %59 = tt.broadcast %57 {loop.cluster = 2 : i32, loop.stage = 0 : i32} : tensor<1x32xi1, #blocked> -> tensor<32x32xi1, #blocked>
      %60 = tt.load %55, %59, %cst_4 {loop.cluster = 2 : i32, loop.stage = 0 : i32} : tensor<32x32x!tt.ptr<f16>, #blocked>
      %61 = ttg.convert_layout %60 {loop.cluster = 0 : i32, loop.stage = 2 : i32} : tensor<32x32xf16, #blocked> -> tensor<32x32xf16, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 2}>>
      %62 = tt.dot %34, %61, %cst_1, inputPrecision = tf32 {loop.cluster = 0 : i32, loop.stage = 2 : i32} : tensor<32x32xf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 2}>> * tensor<32x32xf16, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 2}>> -> tensor<32x32xf32, #mma>
      %63 = arith.mulf %62, %cst_0 {loop.cluster = 0 : i32, loop.stage = 2 : i32} : tensor<32x32xf32, #mma>
      %64 = arith.select %58, %63, %cst {loop.cluster = 0 : i32, loop.stage = 2 : i32} : tensor<32x32xi1, #mma>, tensor<32x32xf32, #mma>
      %65 = "tt.reduce"(%64) <{axis = 1 : i32}> ({
      ^bb0(%arg8: f32, %arg9: f32):
        %91 = arith.maxnumf %arg8, %arg9 : f32
        tt.reduce.return %91 : f32
      }) {loop.cluster = 0 : i32, loop.stage = 2 : i32} : (tensor<32x32xf32, #mma>) -> tensor<32xf32, #ttg.slice<{dim = 1, parent = #mma}>>
      %66 = arith.maxnumf %arg5, %65 {loop.cluster = 0 : i32, loop.stage = 2 : i32} : tensor<32xf32, #ttg.slice<{dim = 1, parent = #mma}>>
      %67 = arith.subf %arg5, %66 {loop.cluster = 0 : i32, loop.stage = 2 : i32} : tensor<32xf32, #ttg.slice<{dim = 1, parent = #mma}>>
      %68 = math.exp2 %67 {loop.cluster = 0 : i32, loop.stage = 2 : i32} : tensor<32xf32, #ttg.slice<{dim = 1, parent = #mma}>>
      %69 = tt.expand_dims %66 {axis = 1 : i32, loop.cluster = 0 : i32, loop.stage = 2 : i32} : tensor<32xf32, #ttg.slice<{dim = 1, parent = #mma}>> -> tensor<32x1xf32, #mma>
      %70 = tt.broadcast %69 {loop.cluster = 0 : i32, loop.stage = 2 : i32} : tensor<32x1xf32, #mma> -> tensor<32x32xf32, #mma>
      %71 = arith.subf %64, %70 {loop.cluster = 0 : i32, loop.stage = 2 : i32} : tensor<32x32xf32, #mma>
      %72 = math.exp2 %71 {loop.cluster = 0 : i32, loop.stage = 2 : i32} : tensor<32x32xf32, #mma>
      %73 = tt.expand_dims %50 {axis = 1 : i32, loop.cluster = 2 : i32, loop.stage = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked1}>> -> tensor<32x1xi32, #blocked1>
      %74 = arith.muli %73, %cst_6 {loop.cluster = 2 : i32, loop.stage = 0 : i32} : tensor<32x1xi32, #blocked1>
      %75 = tt.addptr %35, %74 {loop.cluster = 2 : i32, loop.stage = 0 : i32} : tensor<32x1x!tt.ptr<f16>, #blocked1>, tensor<32x1xi32, #blocked1>
      %76 = tt.broadcast %75 {loop.cluster = 2 : i32, loop.stage = 0 : i32} : tensor<32x1x!tt.ptr<f16>, #blocked1> -> tensor<32x32x!tt.ptr<f16>, #blocked1>
      %77 = tt.addptr %76, %21 {loop.cluster = 2 : i32, loop.stage = 0 : i32} : tensor<32x32x!tt.ptr<f16>, #blocked1>, tensor<32x32xi32, #blocked1>
      %78 = arith.cmpi slt, %73, %cst_8 {loop.cluster = 2 : i32, loop.stage = 0 : i32} : tensor<32x1xi32, #blocked1>
      %79 = tt.broadcast %78 {loop.cluster = 2 : i32, loop.stage = 0 : i32} : tensor<32x1xi1, #blocked1> -> tensor<32x32xi1, #blocked1>
      %80 = tt.load %77, %79, %cst_5 {loop.cluster = 2 : i32, loop.stage = 0 : i32} : tensor<32x32x!tt.ptr<f16>, #blocked1>
      %81 = tt.expand_dims %68 {axis = 1 : i32, loop.cluster = 0 : i32, loop.stage = 2 : i32} : tensor<32xf32, #ttg.slice<{dim = 1, parent = #mma}>> -> tensor<32x1xf32, #mma>
      %82 = tt.broadcast %81 {loop.cluster = 0 : i32, loop.stage = 2 : i32} : tensor<32x1xf32, #mma> -> tensor<32x32xf32, #mma>
      %83 = arith.mulf %arg7, %82 {loop.cluster = 0 : i32, loop.stage = 2 : i32} : tensor<32x32xf32, #mma>
      %84 = arith.truncf %72 {loop.cluster = 0 : i32, loop.stage = 2 : i32} : tensor<32x32xf32, #mma> to tensor<32x32xf16, #mma>
      %85 = ttg.convert_layout %84 {loop.cluster = 0 : i32, loop.stage = 2 : i32} : tensor<32x32xf16, #mma> -> tensor<32x32xf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 2}>>
      %86 = ttg.convert_layout %80 {loop.cluster = 0 : i32, loop.stage = 2 : i32} : tensor<32x32xf16, #blocked1> -> tensor<32x32xf16, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 2}>>
      %87 = tt.dot %85, %86, %83, inputPrecision = tf32 {loop.cluster = 0 : i32, loop.stage = 2 : i32} : tensor<32x32xf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 2}>> * tensor<32x32xf16, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 2}>> -> tensor<32x32xf32, #mma>
      %88 = arith.mulf %arg6, %68 {loop.cluster = 0 : i32, loop.stage = 2 : i32} : tensor<32xf32, #ttg.slice<{dim = 1, parent = #mma}>>
      %89 = "tt.reduce"(%72) <{axis = 1 : i32}> ({
      ^bb0(%arg8: f32, %arg9: f32):
        %91 = arith.addf %arg8, %arg9 : f32
        tt.reduce.return %91 : f32
      }) {loop.cluster = 0 : i32, loop.stage = 2 : i32} : (tensor<32x32xf32, #mma>) -> tensor<32xf32, #ttg.slice<{dim = 1, parent = #mma}>>
      %90 = arith.addf %88, %89 {loop.cluster = 0 : i32, loop.stage = 2 : i32} : tensor<32xf32, #ttg.slice<{dim = 1, parent = #mma}>>
      scf.yield %66, %90, %87 : tensor<32xf32, #ttg.slice<{dim = 1, parent = #mma}>>, tensor<32xf32, #ttg.slice<{dim = 1, parent = #mma}>>, tensor<32x32xf32, #mma>
    } {tt.scheduled_max_stage = 2 : i32}
    %37 = tt.expand_dims %36#1 {axis = 1 : i32} : tensor<32xf32, #ttg.slice<{dim = 1, parent = #mma}>> -> tensor<32x1xf32, #mma>
    %38 = tt.broadcast %37 : tensor<32x1xf32, #mma> -> tensor<32x32xf32, #mma>
    %39 = arith.divf %36#2, %38 : tensor<32x32xf32, #mma>
    %40 = tt.splat %arg3 : !tt.ptr<f32> -> tensor<32x1x!tt.ptr<f32>, #blocked2>
    %41 = tt.addptr %40, %13 : tensor<32x1x!tt.ptr<f32>, #blocked2>, tensor<32x1xi32, #blocked2>
    %42 = tt.broadcast %41 : tensor<32x1x!tt.ptr<f32>, #blocked2> -> tensor<32x32x!tt.ptr<f32>, #blocked2>
    %43 = tt.addptr %42, %22 : tensor<32x32x!tt.ptr<f32>, #blocked2>, tensor<32x32xi32, #blocked2>
    %44 = ttg.convert_layout %39 : tensor<32x32xf32, #mma> -> tensor<32x32xf32, #blocked2>
    tt.store %43, %44, %27 : tensor<32x32x!tt.ptr<f32>, #blocked2>
    tt.return
  }
}

