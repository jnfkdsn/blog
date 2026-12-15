#blocked = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [2, 16], warpsPerCTA = [4, 1], order = [1, 0]}>
#blocked1 = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [4, 8], warpsPerCTA = [4, 1], order = [1, 0]}>
#blocked2 = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [8, 4], warpsPerCTA = [4, 1], order = [1, 0]}>
#mma = #ttg.nvidia_mma<{versionMajor = 2, versionMinor = 0, warpsPerCTA = [1, 4], instrShape = [16, 8]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:89", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @matmul(%arg0: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %arg1: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %arg2: !tt.ptr<f32> {tt.divisibility = 16 : i32}, %arg3: !tt.ptr<f32> {tt.divisibility = 16 : i32}) attributes {noinline = false} {
    %cst = arith.constant dense<128> : tensor<32x1xi32, #blocked>
    %cst_0 = arith.constant dense<128> : tensor<32x1xi32, #blocked1>
    %cst_1 = arith.constant dense<128> : tensor<32x1xi32, #blocked2>
    %cst_2 = arith.constant dense<64> : tensor<32x1xi32, #blocked>
    %cst_3 = arith.constant dense<64> : tensor<32x1xi32, #blocked2>
    %cst_4 = arith.constant dense<128> : tensor<1x32xi32, #blocked2>
    %cst_5 = arith.constant dense<128> : tensor<1x64xi32, #blocked>
    %cst_6 = arith.constant dense<128> : tensor<1x64xi32, #blocked1>
    %c0_i32 = arith.constant 0 : i32
    %c128_i32 = arith.constant 128 : i32
    %c64_i32 = arith.constant 64 : i32
    %c32_i32 = arith.constant 32 : i32
    %cst_7 = arith.constant dense<0.000000e+00> : tensor<32x32xf16, #blocked2>
    %cst_8 = arith.constant dense<0.000000e+00> : tensor<32x64xf16, #blocked1>
    %cst_9 = arith.constant dense<0.000000e+00> : tensor<32x64xf32, #mma>
    %0 = tt.get_program_id x : i32
    %1 = arith.muli %0, %c32_i32 : i32
    %2 = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked2}>>
    %3 = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked2}>>
    %4 = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked1}>>
    %5 = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked}>>
    %6 = tt.splat %1 : i32 -> tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked2}>>
    %7 = tt.splat %1 : i32 -> tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked}>>
    %8 = arith.addi %6, %2 : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked2}>>
    %9 = arith.addi %7, %5 : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked}>>
    %10 = tt.get_program_id y : i32
    %11 = arith.muli %10, %c64_i32 : i32
    %12 = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 0, parent = #blocked1}>>
    %13 = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 0, parent = #blocked}>>
    %14 = tt.splat %11 : i32 -> tensor<64xi32, #ttg.slice<{dim = 0, parent = #blocked1}>>
    %15 = tt.splat %11 : i32 -> tensor<64xi32, #ttg.slice<{dim = 0, parent = #blocked}>>
    %16 = arith.addi %14, %12 : tensor<64xi32, #ttg.slice<{dim = 0, parent = #blocked1}>>
    %17 = arith.addi %15, %13 : tensor<64xi32, #ttg.slice<{dim = 0, parent = #blocked}>>
    %18 = tt.expand_dims %8 {axis = 1 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked2}>> -> tensor<32x1xi32, #blocked2>
    %19 = arith.muli %18, %cst_1 : tensor<32x1xi32, #blocked2>
    %20 = tt.splat %arg0 : !tt.ptr<f16> -> tensor<32x1x!tt.ptr<f16>, #blocked2>
    %21 = tt.addptr %20, %19 : tensor<32x1x!tt.ptr<f16>, #blocked2>, tensor<32x1xi32, #blocked2>
    %22 = tt.broadcast %21 : tensor<32x1x!tt.ptr<f16>, #blocked2> -> tensor<32x32x!tt.ptr<f16>, #blocked2>
    %23 = arith.cmpi slt, %18, %cst_3 : tensor<32x1xi32, #blocked2>
    %24 = tt.broadcast %23 : tensor<32x1xi1, #blocked2> -> tensor<32x32xi1, #blocked2>
    %25 = tt.splat %arg1 : !tt.ptr<f16> -> tensor<32x1x!tt.ptr<f16>, #blocked1>
    %26 = tt.expand_dims %16 {axis = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 0, parent = #blocked1}>> -> tensor<1x64xi32, #blocked1>
    %27 = tt.broadcast %26 : tensor<1x64xi32, #blocked1> -> tensor<32x64xi32, #blocked1>
    %28 = arith.cmpi slt, %26, %cst_6 : tensor<1x64xi32, #blocked1>
    %29 = tt.broadcast %28 : tensor<1x64xi1, #blocked1> -> tensor<32x64xi1, #blocked1>
    %30 = scf.for %arg4 = %c0_i32 to %c128_i32 step %c32_i32 iter_args(%arg5 = %cst_9) -> (tensor<32x64xf32, #mma>)  : i32 {
      %45 = tt.splat %arg4 {loop.cluster = 2 : i32, loop.stage = 0 : i32} : i32 -> tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked2}>>
      %46 = tt.splat %arg4 {loop.cluster = 2 : i32, loop.stage = 0 : i32} : i32 -> tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked1}>>
      %47 = arith.addi %45, %3 {loop.cluster = 2 : i32, loop.stage = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked2}>>
      %48 = arith.addi %46, %4 {loop.cluster = 2 : i32, loop.stage = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked1}>>
      %49 = tt.expand_dims %47 {axis = 0 : i32, loop.cluster = 2 : i32, loop.stage = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked2}>> -> tensor<1x32xi32, #blocked2>
      %50 = tt.broadcast %49 {loop.cluster = 2 : i32, loop.stage = 0 : i32} : tensor<1x32xi32, #blocked2> -> tensor<32x32xi32, #blocked2>
      %51 = tt.addptr %22, %50 {loop.cluster = 2 : i32, loop.stage = 0 : i32} : tensor<32x32x!tt.ptr<f16>, #blocked2>, tensor<32x32xi32, #blocked2>
      %52 = arith.cmpi slt, %49, %cst_4 {loop.cluster = 2 : i32, loop.stage = 0 : i32} : tensor<1x32xi32, #blocked2>
      %53 = tt.broadcast %52 {loop.cluster = 2 : i32, loop.stage = 0 : i32} : tensor<1x32xi1, #blocked2> -> tensor<32x32xi1, #blocked2>
      %54 = arith.andi %24, %53 {loop.cluster = 2 : i32, loop.stage = 0 : i32} : tensor<32x32xi1, #blocked2>
      %55 = tt.load %51, %54, %cst_7 {loop.cluster = 2 : i32, loop.stage = 0 : i32} : tensor<32x32x!tt.ptr<f16>, #blocked2>
      %56 = tt.expand_dims %48 {axis = 1 : i32, loop.cluster = 2 : i32, loop.stage = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked1}>> -> tensor<32x1xi32, #blocked1>
      %57 = arith.muli %56, %cst_0 {loop.cluster = 2 : i32, loop.stage = 0 : i32} : tensor<32x1xi32, #blocked1>
      %58 = tt.addptr %25, %57 {loop.cluster = 2 : i32, loop.stage = 0 : i32} : tensor<32x1x!tt.ptr<f16>, #blocked1>, tensor<32x1xi32, #blocked1>
      %59 = tt.broadcast %58 {loop.cluster = 2 : i32, loop.stage = 0 : i32} : tensor<32x1x!tt.ptr<f16>, #blocked1> -> tensor<32x64x!tt.ptr<f16>, #blocked1>
      %60 = tt.addptr %59, %27 {loop.cluster = 2 : i32, loop.stage = 0 : i32} : tensor<32x64x!tt.ptr<f16>, #blocked1>, tensor<32x64xi32, #blocked1>
      %61 = arith.cmpi slt, %56, %cst_0 {loop.cluster = 2 : i32, loop.stage = 0 : i32} : tensor<32x1xi32, #blocked1>
      %62 = tt.broadcast %61 {loop.cluster = 2 : i32, loop.stage = 0 : i32} : tensor<32x1xi1, #blocked1> -> tensor<32x64xi1, #blocked1>
      %63 = arith.andi %62, %29 {loop.cluster = 2 : i32, loop.stage = 0 : i32} : tensor<32x64xi1, #blocked1>
      %64 = tt.load %60, %63, %cst_8 {loop.cluster = 2 : i32, loop.stage = 0 : i32} : tensor<32x64x!tt.ptr<f16>, #blocked1>
      %65 = ttg.convert_layout %55 {loop.cluster = 0 : i32, loop.stage = 2 : i32} : tensor<32x32xf16, #blocked2> -> tensor<32x32xf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 2}>>
      %66 = ttg.convert_layout %64 {loop.cluster = 0 : i32, loop.stage = 2 : i32} : tensor<32x64xf16, #blocked1> -> tensor<32x64xf16, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 2}>>
      %67 = tt.dot %65, %66, %arg5, inputPrecision = tf32 {loop.cluster = 0 : i32, loop.stage = 2 : i32} : tensor<32x32xf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 2}>> * tensor<32x64xf16, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 2}>> -> tensor<32x64xf32, #mma>
      scf.yield %67 : tensor<32x64xf32, #mma>
    } {tt.scheduled_max_stage = 2 : i32}
    %31 = tt.expand_dims %9 {axis = 1 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked}>> -> tensor<32x1xi32, #blocked>
    %32 = arith.muli %31, %cst : tensor<32x1xi32, #blocked>
    %33 = tt.splat %arg3 : !tt.ptr<f32> -> tensor<32x1x!tt.ptr<f32>, #blocked>
    %34 = tt.addptr %33, %32 : tensor<32x1x!tt.ptr<f32>, #blocked>, tensor<32x1xi32, #blocked>
    %35 = tt.expand_dims %17 {axis = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 0, parent = #blocked}>> -> tensor<1x64xi32, #blocked>
    %36 = tt.broadcast %34 : tensor<32x1x!tt.ptr<f32>, #blocked> -> tensor<32x64x!tt.ptr<f32>, #blocked>
    %37 = tt.broadcast %35 : tensor<1x64xi32, #blocked> -> tensor<32x64xi32, #blocked>
    %38 = tt.addptr %36, %37 : tensor<32x64x!tt.ptr<f32>, #blocked>, tensor<32x64xi32, #blocked>
    %39 = arith.cmpi slt, %31, %cst_2 : tensor<32x1xi32, #blocked>
    %40 = arith.cmpi slt, %35, %cst_5 : tensor<1x64xi32, #blocked>
    %41 = tt.broadcast %39 : tensor<32x1xi1, #blocked> -> tensor<32x64xi1, #blocked>
    %42 = tt.broadcast %40 : tensor<1x64xi1, #blocked> -> tensor<32x64xi1, #blocked>
    %43 = arith.andi %41, %42 : tensor<32x64xi1, #blocked>
    %44 = ttg.convert_layout %30 : tensor<32x64xf32, #mma> -> tensor<32x64xf32, #blocked>
    tt.store %38, %44, %43 : tensor<32x64x!tt.ptr<f32>, #blocked>
    tt.return
  }
}

