#blocked = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [8, 4], warpsPerCTA = [4, 1], order = [1, 0]}>
#blocked1 = #ttg.blocked<{sizePerThread = [8, 1], threadsPerWarp = [4, 8], warpsPerCTA = [1, 4], order = [0, 1]}>
#blocked2 = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [4, 8], warpsPerCTA = [4, 1], order = [1, 0]}>
#mma = #ttg.nvidia_mma<{versionMajor = 2, versionMinor = 0, warpsPerCTA = [1, 4], instrShape = [16, 8]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:89", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @attention(%arg0: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %arg1: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %arg2: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %arg3: !tt.ptr<f32> {tt.divisibility = 16 : i32}) attributes {noinline = false} {
    %cst = arith.constant dense<0xFF800000> : tensor<16x64xf32, #mma>
    %cst_0 = arith.constant dense<0.255034864> : tensor<16x64xf32, #mma>
    %cst_1 = arith.constant dense<0.000000e+00> : tensor<16x32xf32, #mma>
    %cst_2 = arith.constant dense<0.000000e+00> : tensor<16xf32, #ttg.slice<{dim = 1, parent = #mma}>>
    %cst_3 = arith.constant dense<0xFF800000> : tensor<16xf32, #ttg.slice<{dim = 1, parent = #mma}>>
    %c0_i32 = arith.constant 0 : i32
    %c128_i32 = arith.constant 128 : i32
    %c64_i32 = arith.constant 64 : i32
    %cst_4 = arith.constant dense<0.000000e+00> : tensor<64x32xf16, #blocked>
    %cst_5 = arith.constant dense<0.000000e+00> : tensor<32x64xf16, #blocked1>
    %cst_6 = arith.constant dense<0.000000e+00> : tensor<16x32xf16, #blocked2>
    %c16_i32 = arith.constant 16 : i32
    %cst_7 = arith.constant dense<32> : tensor<16x1xi32, #blocked2>
    %cst_8 = arith.constant dense<128> : tensor<16x1xi32, #blocked2>
    %cst_9 = arith.constant dense<32> : tensor<1x64xi32, #blocked1>
    %cst_10 = arith.constant dense<128> : tensor<1x64xi32, #blocked1>
    %cst_11 = arith.constant dense<0.000000e+00> : tensor<16x64xf32, #mma>
    %cst_12 = arith.constant dense<32> : tensor<64x1xi32, #blocked>
    %cst_13 = arith.constant dense<128> : tensor<64x1xi32, #blocked>
    %cst_14 = arith.constant dense<128> : tensor<1x64xi32, #mma>
    %0 = tt.get_program_id x : i32
    %1 = arith.muli %0, %c16_i32 : i32
    %2 = tt.make_range {end = 16 : i32, start = 0 : i32} : tensor<16xi32, #ttg.slice<{dim = 1, parent = #blocked2}>>
    %3 = tt.splat %1 : i32 -> tensor<16xi32, #ttg.slice<{dim = 1, parent = #blocked2}>>
    %4 = arith.addi %3, %2 : tensor<16xi32, #ttg.slice<{dim = 1, parent = #blocked2}>>
    %5 = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 0, parent = #blocked1}>>
    %6 = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 0, parent = #mma}>>
    %7 = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 1, parent = #blocked}>>
    %8 = tt.expand_dims %4 {axis = 1 : i32} : tensor<16xi32, #ttg.slice<{dim = 1, parent = #blocked2}>> -> tensor<16x1xi32, #blocked2>
    %9 = arith.muli %8, %cst_7 : tensor<16x1xi32, #blocked2>
    %10 = tt.splat %arg0 : !tt.ptr<f16> -> tensor<16x1x!tt.ptr<f16>, #blocked2>
    %11 = tt.addptr %10, %9 : tensor<16x1x!tt.ptr<f16>, #blocked2>, tensor<16x1xi32, #blocked2>
    %12 = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked2}>>
    %13 = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked}>>
    %14 = tt.expand_dims %12 {axis = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked2}>> -> tensor<1x32xi32, #blocked2>
    %15 = tt.expand_dims %13 {axis = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked}>> -> tensor<1x32xi32, #blocked>
    %16 = tt.broadcast %11 : tensor<16x1x!tt.ptr<f16>, #blocked2> -> tensor<16x32x!tt.ptr<f16>, #blocked2>
    %17 = tt.broadcast %14 : tensor<1x32xi32, #blocked2> -> tensor<16x32xi32, #blocked2>
    %18 = tt.addptr %16, %17 : tensor<16x32x!tt.ptr<f16>, #blocked2>, tensor<16x32xi32, #blocked2>
    %19 = arith.cmpi slt, %8, %cst_8 : tensor<16x1xi32, #blocked2>
    %20 = tt.broadcast %19 : tensor<16x1xi1, #blocked2> -> tensor<16x32xi1, #blocked2>
    %21 = tt.load %18, %20, %cst_6 : tensor<16x32x!tt.ptr<f16>, #blocked2>
    %22 = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked1}>>
    %23 = tt.expand_dims %22 {axis = 1 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked1}>> -> tensor<32x1xi32, #blocked1>
    %24 = tt.splat %arg1 : !tt.ptr<f16> -> tensor<32x1x!tt.ptr<f16>, #blocked1>
    %25 = tt.addptr %24, %23 : tensor<32x1x!tt.ptr<f16>, #blocked1>, tensor<32x1xi32, #blocked1>
    %26 = tt.broadcast %25 : tensor<32x1x!tt.ptr<f16>, #blocked1> -> tensor<32x64x!tt.ptr<f16>, #blocked1>
    %27 = ttg.convert_layout %21 : tensor<16x32xf16, #blocked2> -> tensor<16x32xf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 2}>>
    %28 = tt.splat %arg2 : !tt.ptr<f16> -> tensor<64x1x!tt.ptr<f16>, #blocked>
    %29 = tt.broadcast %15 : tensor<1x32xi32, #blocked> -> tensor<64x32xi32, #blocked>
    %30:3 = scf.for %arg4 = %c0_i32 to %c128_i32 step %c64_i32 iter_args(%arg5 = %cst_3, %arg6 = %cst_2, %arg7 = %cst_1) -> (tensor<16xf32, #ttg.slice<{dim = 1, parent = #mma}>>, tensor<16xf32, #ttg.slice<{dim = 1, parent = #mma}>>, tensor<16x32xf32, #mma>)  : i32 {
      %39 = tt.splat %arg4 {loop.cluster = 2 : i32, loop.stage = 0 : i32} : i32 -> tensor<64xi32, #ttg.slice<{dim = 0, parent = #blocked1}>>
      %40 = tt.splat %arg4 {loop.cluster = 0 : i32, loop.stage = 2 : i32} : i32 -> tensor<64xi32, #ttg.slice<{dim = 0, parent = #mma}>>
      %41 = tt.splat %arg4 {loop.cluster = 2 : i32, loop.stage = 0 : i32} : i32 -> tensor<64xi32, #ttg.slice<{dim = 1, parent = #blocked}>>
      %42 = arith.addi %39, %5 {loop.cluster = 2 : i32, loop.stage = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 0, parent = #blocked1}>>
      %43 = arith.addi %40, %6 {loop.cluster = 0 : i32, loop.stage = 2 : i32} : tensor<64xi32, #ttg.slice<{dim = 0, parent = #mma}>>
      %44 = arith.addi %41, %7 {loop.cluster = 2 : i32, loop.stage = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 1, parent = #blocked}>>
      %45 = tt.expand_dims %42 {axis = 0 : i32, loop.cluster = 2 : i32, loop.stage = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 0, parent = #blocked1}>> -> tensor<1x64xi32, #blocked1>
      %46 = tt.expand_dims %43 {axis = 0 : i32, loop.cluster = 0 : i32, loop.stage = 2 : i32} : tensor<64xi32, #ttg.slice<{dim = 0, parent = #mma}>> -> tensor<1x64xi32, #mma>
      %47 = arith.muli %45, %cst_9 {loop.cluster = 2 : i32, loop.stage = 0 : i32} : tensor<1x64xi32, #blocked1>
      %48 = tt.broadcast %47 {loop.cluster = 2 : i32, loop.stage = 0 : i32} : tensor<1x64xi32, #blocked1> -> tensor<32x64xi32, #blocked1>
      %49 = tt.addptr %26, %48 {loop.cluster = 2 : i32, loop.stage = 0 : i32} : tensor<32x64x!tt.ptr<f16>, #blocked1>, tensor<32x64xi32, #blocked1>
      %50 = arith.cmpi slt, %45, %cst_10 {loop.cluster = 2 : i32, loop.stage = 0 : i32} : tensor<1x64xi32, #blocked1>
      %51 = arith.cmpi slt, %46, %cst_14 {loop.cluster = 0 : i32, loop.stage = 2 : i32} : tensor<1x64xi32, #mma>
      %52 = tt.broadcast %50 {loop.cluster = 2 : i32, loop.stage = 0 : i32} : tensor<1x64xi1, #blocked1> -> tensor<32x64xi1, #blocked1>
      %53 = tt.load %49, %52, %cst_5 {loop.cluster = 2 : i32, loop.stage = 0 : i32} : tensor<32x64x!tt.ptr<f16>, #blocked1>
      %54 = ttg.convert_layout %53 {loop.cluster = 0 : i32, loop.stage = 2 : i32} : tensor<32x64xf16, #blocked1> -> tensor<32x64xf16, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 2}>>
      %55 = tt.dot %27, %54, %cst_11, inputPrecision = tf32 {loop.cluster = 0 : i32, loop.stage = 2 : i32} : tensor<16x32xf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 2}>> * tensor<32x64xf16, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 2}>> -> tensor<16x64xf32, #mma>
      %56 = arith.mulf %55, %cst_0 {loop.cluster = 0 : i32, loop.stage = 2 : i32} : tensor<16x64xf32, #mma>
      %57 = tt.broadcast %51 {loop.cluster = 0 : i32, loop.stage = 2 : i32} : tensor<1x64xi1, #mma> -> tensor<16x64xi1, #mma>
      %58 = arith.select %57, %56, %cst {loop.cluster = 0 : i32, loop.stage = 2 : i32} : tensor<16x64xi1, #mma>, tensor<16x64xf32, #mma>
      %59 = "tt.reduce"(%58) <{axis = 1 : i32}> ({
      ^bb0(%arg8: f32, %arg9: f32):
        %85 = arith.maxnumf %arg8, %arg9 : f32
        tt.reduce.return %85 : f32
      }) {loop.cluster = 0 : i32, loop.stage = 2 : i32} : (tensor<16x64xf32, #mma>) -> tensor<16xf32, #ttg.slice<{dim = 1, parent = #mma}>>
      %60 = arith.maxnumf %arg5, %59 {loop.cluster = 0 : i32, loop.stage = 2 : i32} : tensor<16xf32, #ttg.slice<{dim = 1, parent = #mma}>>
      %61 = arith.subf %arg5, %60 {loop.cluster = 0 : i32, loop.stage = 2 : i32} : tensor<16xf32, #ttg.slice<{dim = 1, parent = #mma}>>
      %62 = math.exp2 %61 {loop.cluster = 0 : i32, loop.stage = 2 : i32} : tensor<16xf32, #ttg.slice<{dim = 1, parent = #mma}>>
      %63 = tt.expand_dims %60 {axis = 1 : i32, loop.cluster = 0 : i32, loop.stage = 2 : i32} : tensor<16xf32, #ttg.slice<{dim = 1, parent = #mma}>> -> tensor<16x1xf32, #mma>
      %64 = tt.broadcast %63 {loop.cluster = 0 : i32, loop.stage = 2 : i32} : tensor<16x1xf32, #mma> -> tensor<16x64xf32, #mma>
      %65 = arith.subf %58, %64 {loop.cluster = 0 : i32, loop.stage = 2 : i32} : tensor<16x64xf32, #mma>
      %66 = math.exp2 %65 {loop.cluster = 0 : i32, loop.stage = 2 : i32} : tensor<16x64xf32, #mma>
      %67 = tt.expand_dims %44 {axis = 1 : i32, loop.cluster = 2 : i32, loop.stage = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 1, parent = #blocked}>> -> tensor<64x1xi32, #blocked>
      %68 = arith.muli %67, %cst_12 {loop.cluster = 2 : i32, loop.stage = 0 : i32} : tensor<64x1xi32, #blocked>
      %69 = tt.addptr %28, %68 {loop.cluster = 2 : i32, loop.stage = 0 : i32} : tensor<64x1x!tt.ptr<f16>, #blocked>, tensor<64x1xi32, #blocked>
      %70 = tt.broadcast %69 {loop.cluster = 2 : i32, loop.stage = 0 : i32} : tensor<64x1x!tt.ptr<f16>, #blocked> -> tensor<64x32x!tt.ptr<f16>, #blocked>
      %71 = tt.addptr %70, %29 {loop.cluster = 2 : i32, loop.stage = 0 : i32} : tensor<64x32x!tt.ptr<f16>, #blocked>, tensor<64x32xi32, #blocked>
      %72 = arith.cmpi slt, %67, %cst_13 {loop.cluster = 2 : i32, loop.stage = 0 : i32} : tensor<64x1xi32, #blocked>
      %73 = tt.broadcast %72 {loop.cluster = 2 : i32, loop.stage = 0 : i32} : tensor<64x1xi1, #blocked> -> tensor<64x32xi1, #blocked>
      %74 = tt.load %71, %73, %cst_4 {loop.cluster = 2 : i32, loop.stage = 0 : i32} : tensor<64x32x!tt.ptr<f16>, #blocked>
      %75 = tt.expand_dims %62 {axis = 1 : i32, loop.cluster = 0 : i32, loop.stage = 2 : i32} : tensor<16xf32, #ttg.slice<{dim = 1, parent = #mma}>> -> tensor<16x1xf32, #mma>
      %76 = tt.broadcast %75 {loop.cluster = 0 : i32, loop.stage = 2 : i32} : tensor<16x1xf32, #mma> -> tensor<16x32xf32, #mma>
      %77 = arith.mulf %arg7, %76 {loop.cluster = 0 : i32, loop.stage = 2 : i32} : tensor<16x32xf32, #mma>
      %78 = arith.truncf %66 {loop.cluster = 0 : i32, loop.stage = 2 : i32} : tensor<16x64xf32, #mma> to tensor<16x64xf16, #mma>
      %79 = ttg.convert_layout %78 {loop.cluster = 0 : i32, loop.stage = 2 : i32} : tensor<16x64xf16, #mma> -> tensor<16x64xf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 2}>>
      %80 = ttg.convert_layout %74 {loop.cluster = 0 : i32, loop.stage = 2 : i32} : tensor<64x32xf16, #blocked> -> tensor<64x32xf16, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 2}>>
      %81 = tt.dot %79, %80, %77, inputPrecision = tf32 {loop.cluster = 0 : i32, loop.stage = 2 : i32} : tensor<16x64xf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 2}>> * tensor<64x32xf16, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 2}>> -> tensor<16x32xf32, #mma>
      %82 = arith.mulf %arg6, %62 {loop.cluster = 0 : i32, loop.stage = 2 : i32} : tensor<16xf32, #ttg.slice<{dim = 1, parent = #mma}>>
      %83 = "tt.reduce"(%66) <{axis = 1 : i32}> ({
      ^bb0(%arg8: f32, %arg9: f32):
        %85 = arith.addf %arg8, %arg9 : f32
        tt.reduce.return %85 : f32
      }) {loop.cluster = 0 : i32, loop.stage = 2 : i32} : (tensor<16x64xf32, #mma>) -> tensor<16xf32, #ttg.slice<{dim = 1, parent = #mma}>>
      %84 = arith.addf %82, %83 {loop.cluster = 0 : i32, loop.stage = 2 : i32} : tensor<16xf32, #ttg.slice<{dim = 1, parent = #mma}>>
      scf.yield %60, %84, %81 : tensor<16xf32, #ttg.slice<{dim = 1, parent = #mma}>>, tensor<16xf32, #ttg.slice<{dim = 1, parent = #mma}>>, tensor<16x32xf32, #mma>
    } {tt.scheduled_max_stage = 2 : i32}
    %31 = tt.expand_dims %30#1 {axis = 1 : i32} : tensor<16xf32, #ttg.slice<{dim = 1, parent = #mma}>> -> tensor<16x1xf32, #mma>
    %32 = tt.broadcast %31 : tensor<16x1xf32, #mma> -> tensor<16x32xf32, #mma>
    %33 = arith.divf %30#2, %32 : tensor<16x32xf32, #mma>
    %34 = tt.splat %arg3 : !tt.ptr<f32> -> tensor<16x1x!tt.ptr<f32>, #blocked2>
    %35 = tt.addptr %34, %9 : tensor<16x1x!tt.ptr<f32>, #blocked2>, tensor<16x1xi32, #blocked2>
    %36 = tt.broadcast %35 : tensor<16x1x!tt.ptr<f32>, #blocked2> -> tensor<16x32x!tt.ptr<f32>, #blocked2>
    %37 = tt.addptr %36, %17 : tensor<16x32x!tt.ptr<f32>, #blocked2>, tensor<16x32xi32, #blocked2>
    %38 = ttg.convert_layout %33 : tensor<16x32xf32, #mma> -> tensor<16x32xf32, #blocked2>
    tt.store %37, %38, %20 : tensor<16x32x!tt.ptr<f32>, #blocked2>
    tt.return
  }
}

