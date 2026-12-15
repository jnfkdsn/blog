#blocked = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [4, 8], warpsPerCTA = [4, 1], order = [1, 0]}>
#blocked1 = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [8, 4], warpsPerCTA = [4, 1], order = [1, 0]}>
#blocked2 = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [2, 16], warpsPerCTA = [4, 1], order = [1, 0]}>
#mma = #ttg.nvidia_mma<{versionMajor = 2, versionMinor = 0, warpsPerCTA = [1, 4], instrShape = [16, 8]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:89", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @matmul(%arg0: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %arg1: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %arg2: !tt.ptr<f32> {tt.divisibility = 16 : i32}, %arg3: !tt.ptr<f32> {tt.divisibility = 16 : i32}) attributes {noinline = false} {
    %cst = arith.constant dense<0.000000e+00> : tensor<32x64xf32, #mma>
    %c0_i32 = arith.constant 0 : i32
    %c128_i32 = arith.constant 128 : i32
    %cst_0 = arith.constant dense<0.000000e+00> : tensor<32x64xf16, #blocked>
    %cst_1 = arith.constant dense<0.000000e+00> : tensor<32x32xf16, #blocked1>
    %c32_i32 = arith.constant 32 : i32
    %c64_i32 = arith.constant 64 : i32
    %cst_2 = arith.constant dense<128> : tensor<32x1xi32, #blocked2>
    %cst_3 = arith.constant dense<128> : tensor<32x1xi32, #blocked>
    %cst_4 = arith.constant dense<128> : tensor<32x1xi32, #blocked1>
    %cst_5 = arith.constant dense<64> : tensor<32x1xi32, #blocked2>
    %cst_6 = arith.constant dense<64> : tensor<32x1xi32, #blocked1>
    %cst_7 = arith.constant dense<128> : tensor<1x32xi32, #blocked1>
    %cst_8 = arith.constant dense<128> : tensor<1x64xi32, #blocked2>
    %cst_9 = arith.constant dense<128> : tensor<1x64xi32, #blocked>
    %cst_10 = arith.constant dense<128> : tensor<64xi32, #ttg.slice<{dim = 0, parent = #mma}>>
    %cst_11 = arith.constant dense<0.000000e+00> : tensor<64xf32, #ttg.slice<{dim = 0, parent = #mma}>>
    %0 = tt.get_program_id x : i32
    %1 = arith.muli %0, %c32_i32 : i32
    %2 = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked1}>>
    %3 = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked1}>>
    %4 = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked}>>
    %5 = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked2}>>
    %6 = tt.splat %1 : i32 -> tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked1}>>
    %7 = tt.splat %1 : i32 -> tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked2}>>
    %8 = arith.addi %6, %2 : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked1}>>
    %9 = arith.addi %7, %5 : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked2}>>
    %10 = tt.get_program_id y : i32
    %11 = arith.muli %10, %c64_i32 : i32
    %12 = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 0, parent = #blocked}>>
    %13 = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 0, parent = #mma}>>
    %14 = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 0, parent = #blocked2}>>
    %15 = tt.splat %11 : i32 -> tensor<64xi32, #ttg.slice<{dim = 0, parent = #blocked}>>
    %16 = tt.splat %11 : i32 -> tensor<64xi32, #ttg.slice<{dim = 0, parent = #mma}>>
    %17 = tt.splat %11 : i32 -> tensor<64xi32, #ttg.slice<{dim = 0, parent = #blocked2}>>
    %18 = arith.addi %15, %12 : tensor<64xi32, #ttg.slice<{dim = 0, parent = #blocked}>>
    %19 = arith.addi %16, %13 : tensor<64xi32, #ttg.slice<{dim = 0, parent = #mma}>>
    %20 = arith.addi %17, %14 : tensor<64xi32, #ttg.slice<{dim = 0, parent = #blocked2}>>
    %21 = tt.expand_dims %8 {axis = 1 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked1}>> -> tensor<32x1xi32, #blocked1>
    %22 = arith.muli %21, %cst_4 : tensor<32x1xi32, #blocked1>
    %23 = tt.splat %arg0 : !tt.ptr<f16> -> tensor<32x1x!tt.ptr<f16>, #blocked1>
    %24 = tt.addptr %23, %22 : tensor<32x1x!tt.ptr<f16>, #blocked1>, tensor<32x1xi32, #blocked1>
    %25 = tt.broadcast %24 : tensor<32x1x!tt.ptr<f16>, #blocked1> -> tensor<32x32x!tt.ptr<f16>, #blocked1>
    %26 = arith.cmpi slt, %21, %cst_6 : tensor<32x1xi32, #blocked1>
    %27 = tt.broadcast %26 : tensor<32x1xi1, #blocked1> -> tensor<32x32xi1, #blocked1>
    %28 = tt.splat %arg1 : !tt.ptr<f16> -> tensor<32x1x!tt.ptr<f16>, #blocked>
    %29 = tt.expand_dims %18 {axis = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 0, parent = #blocked}>> -> tensor<1x64xi32, #blocked>
    %30 = tt.broadcast %29 : tensor<1x64xi32, #blocked> -> tensor<32x64xi32, #blocked>
    %31 = arith.cmpi slt, %29, %cst_9 : tensor<1x64xi32, #blocked>
    %32 = tt.broadcast %31 : tensor<1x64xi1, #blocked> -> tensor<32x64xi1, #blocked>
    %33 = scf.for %arg4 = %c0_i32 to %c128_i32 step %c32_i32 iter_args(%arg5 = %cst) -> (tensor<32x64xf32, #mma>)  : i32 {
      %56 = tt.splat %arg4 {loop.cluster = 2 : i32, loop.stage = 0 : i32} : i32 -> tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked1}>>
      %57 = tt.splat %arg4 {loop.cluster = 2 : i32, loop.stage = 0 : i32} : i32 -> tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked}>>
      %58 = arith.addi %56, %3 {loop.cluster = 2 : i32, loop.stage = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked1}>>
      %59 = arith.addi %57, %4 {loop.cluster = 2 : i32, loop.stage = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked}>>
      %60 = tt.expand_dims %58 {axis = 0 : i32, loop.cluster = 2 : i32, loop.stage = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked1}>> -> tensor<1x32xi32, #blocked1>
      %61 = tt.broadcast %60 {loop.cluster = 2 : i32, loop.stage = 0 : i32} : tensor<1x32xi32, #blocked1> -> tensor<32x32xi32, #blocked1>
      %62 = tt.addptr %25, %61 {loop.cluster = 2 : i32, loop.stage = 0 : i32} : tensor<32x32x!tt.ptr<f16>, #blocked1>, tensor<32x32xi32, #blocked1>
      %63 = arith.cmpi slt, %60, %cst_7 {loop.cluster = 2 : i32, loop.stage = 0 : i32} : tensor<1x32xi32, #blocked1>
      %64 = tt.broadcast %63 {loop.cluster = 2 : i32, loop.stage = 0 : i32} : tensor<1x32xi1, #blocked1> -> tensor<32x32xi1, #blocked1>
      %65 = arith.andi %27, %64 {loop.cluster = 2 : i32, loop.stage = 0 : i32} : tensor<32x32xi1, #blocked1>
      %66 = tt.load %62, %65, %cst_1 {loop.cluster = 2 : i32, loop.stage = 0 : i32} : tensor<32x32x!tt.ptr<f16>, #blocked1>
      %67 = tt.expand_dims %59 {axis = 1 : i32, loop.cluster = 2 : i32, loop.stage = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked}>> -> tensor<32x1xi32, #blocked>
      %68 = arith.muli %67, %cst_3 {loop.cluster = 2 : i32, loop.stage = 0 : i32} : tensor<32x1xi32, #blocked>
      %69 = tt.addptr %28, %68 {loop.cluster = 2 : i32, loop.stage = 0 : i32} : tensor<32x1x!tt.ptr<f16>, #blocked>, tensor<32x1xi32, #blocked>
      %70 = tt.broadcast %69 {loop.cluster = 2 : i32, loop.stage = 0 : i32} : tensor<32x1x!tt.ptr<f16>, #blocked> -> tensor<32x64x!tt.ptr<f16>, #blocked>
      %71 = tt.addptr %70, %30 {loop.cluster = 2 : i32, loop.stage = 0 : i32} : tensor<32x64x!tt.ptr<f16>, #blocked>, tensor<32x64xi32, #blocked>
      %72 = arith.cmpi slt, %67, %cst_3 {loop.cluster = 2 : i32, loop.stage = 0 : i32} : tensor<32x1xi32, #blocked>
      %73 = tt.broadcast %72 {loop.cluster = 2 : i32, loop.stage = 0 : i32} : tensor<32x1xi1, #blocked> -> tensor<32x64xi1, #blocked>
      %74 = arith.andi %73, %32 {loop.cluster = 2 : i32, loop.stage = 0 : i32} : tensor<32x64xi1, #blocked>
      %75 = tt.load %71, %74, %cst_0 {loop.cluster = 2 : i32, loop.stage = 0 : i32} : tensor<32x64x!tt.ptr<f16>, #blocked>
      %76 = ttg.convert_layout %66 {loop.cluster = 0 : i32, loop.stage = 2 : i32} : tensor<32x32xf16, #blocked1> -> tensor<32x32xf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 2}>>
      %77 = ttg.convert_layout %75 {loop.cluster = 0 : i32, loop.stage = 2 : i32} : tensor<32x64xf16, #blocked> -> tensor<32x64xf16, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 2}>>
      %78 = tt.dot %76, %77, %arg5, inputPrecision = tf32 {loop.cluster = 0 : i32, loop.stage = 2 : i32} : tensor<32x32xf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 2}>> * tensor<32x64xf16, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 2}>> -> tensor<32x64xf32, #mma>
      scf.yield %78 : tensor<32x64xf32, #mma>
    } {tt.scheduled_max_stage = 2 : i32}
    %34 = tt.splat %arg2 : !tt.ptr<f32> -> tensor<64x!tt.ptr<f32>, #ttg.slice<{dim = 0, parent = #mma}>>
    %35 = tt.addptr %34, %19 : tensor<64x!tt.ptr<f32>, #ttg.slice<{dim = 0, parent = #mma}>>, tensor<64xi32, #ttg.slice<{dim = 0, parent = #mma}>>
    %36 = arith.cmpi slt, %19, %cst_10 : tensor<64xi32, #ttg.slice<{dim = 0, parent = #mma}>>
    %37 = tt.load %35, %36, %cst_11 : tensor<64x!tt.ptr<f32>, #ttg.slice<{dim = 0, parent = #mma}>>
    %38 = tt.expand_dims %37 {axis = 0 : i32} : tensor<64xf32, #ttg.slice<{dim = 0, parent = #mma}>> -> tensor<1x64xf32, #mma>
    %39 = tt.broadcast %38 : tensor<1x64xf32, #mma> -> tensor<32x64xf32, #mma>
    %40 = arith.addf %33, %39 : tensor<32x64xf32, #mma>
    %41 = arith.maxnumf %40, %cst : tensor<32x64xf32, #mma>
    %42 = tt.expand_dims %9 {axis = 1 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked2}>> -> tensor<32x1xi32, #blocked2>
    %43 = arith.muli %42, %cst_2 : tensor<32x1xi32, #blocked2>
    %44 = tt.splat %arg3 : !tt.ptr<f32> -> tensor<32x1x!tt.ptr<f32>, #blocked2>
    %45 = tt.addptr %44, %43 : tensor<32x1x!tt.ptr<f32>, #blocked2>, tensor<32x1xi32, #blocked2>
    %46 = tt.expand_dims %20 {axis = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 0, parent = #blocked2}>> -> tensor<1x64xi32, #blocked2>
    %47 = tt.broadcast %45 : tensor<32x1x!tt.ptr<f32>, #blocked2> -> tensor<32x64x!tt.ptr<f32>, #blocked2>
    %48 = tt.broadcast %46 : tensor<1x64xi32, #blocked2> -> tensor<32x64xi32, #blocked2>
    %49 = tt.addptr %47, %48 : tensor<32x64x!tt.ptr<f32>, #blocked2>, tensor<32x64xi32, #blocked2>
    %50 = arith.cmpi slt, %42, %cst_5 : tensor<32x1xi32, #blocked2>
    %51 = arith.cmpi slt, %46, %cst_8 : tensor<1x64xi32, #blocked2>
    %52 = tt.broadcast %50 : tensor<32x1xi1, #blocked2> -> tensor<32x64xi1, #blocked2>
    %53 = tt.broadcast %51 : tensor<1x64xi1, #blocked2> -> tensor<32x64xi1, #blocked2>
    %54 = arith.andi %52, %53 : tensor<32x64xi1, #blocked2>
    %55 = ttg.convert_layout %41 : tensor<32x64xf32, #mma> -> tensor<32x64xf32, #blocked2>
    tt.store %49, %55, %54 : tensor<32x64x!tt.ptr<f32>, #blocked2>
    tt.return
  }
}

