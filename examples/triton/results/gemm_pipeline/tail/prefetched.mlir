#blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 32], warpsPerCTA = [2, 2], order = [1, 0]}>
#blocked1 = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 32], warpsPerCTA = [4, 1], order = [1, 0]}>
#blocked2 = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
#blocked3 = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 32], warpsPerCTA = [1, 4], order = [0, 1]}>
#mma = #ttg.nvidia_mma<{versionMajor = 2, versionMinor = 0, warpsPerCTA = [1, 4], instrShape = [16, 8]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:89", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @matmul(%arg0: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %arg1: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %arg2: !tt.ptr<f32> {tt.divisibility = 16 : i32}, %arg3: !tt.ptr<f32> {tt.divisibility = 16 : i32}) attributes {noinline = false} {
    %cst = arith.constant dense<33> : tensor<32x1xi32, #blocked>
    %cst_0 = arith.constant dense<33> : tensor<32x1xi32, #blocked1>
    %cst_1 = arith.constant dense<65> : tensor<32x1xi32, #blocked>
    %cst_2 = arith.constant dense<65> : tensor<1x64xi32, #blocked>
    %c0_i32 = arith.constant 0 : i32
    %c33_i32 = arith.constant 33 : i32
    %cst_3 = arith.constant dense<0.000000e+00> : tensor<32x32xf16, #blocked1>
    %cst_4 = arith.constant dense<0.000000e+00> : tensor<32x64xf16, #blocked>
    %c64_i32 = arith.constant 64 : i32
    %c32_i32 = arith.constant 32 : i32
    %cst_5 = arith.constant dense<33> : tensor<1x32xi32, #blocked1>
    %cst_6 = arith.constant dense<0.000000e+00> : tensor<32x64xf32, #mma>
    %0 = tt.get_program_id x : i32
    %1 = arith.muli %0, %c32_i32 : i32
    %2 = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked1}>>
    %3 = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked}>>
    %4 = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked1}>>
    %5 = tt.splat %1 : i32 -> tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked1}>>
    %6 = tt.splat %1 : i32 -> tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked}>>
    %7 = arith.addi %5, %2 : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked1}>>
    %8 = arith.addi %6, %3 : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked}>>
    %9 = tt.get_program_id y : i32
    %10 = arith.muli %9, %c64_i32 : i32
    %11 = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #blocked2>
    %12 = tt.splat %10 : i32 -> tensor<64xi32, #blocked2>
    %13 = arith.addi %12, %11 : tensor<64xi32, #blocked2>
    %14 = tt.expand_dims %7 {axis = 1 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked1}>> -> tensor<32x1xi32, #blocked1>
    %15 = arith.muli %14, %cst_0 : tensor<32x1xi32, #blocked1>
    %16 = tt.splat %arg0 : !tt.ptr<f16> -> tensor<32x1x!tt.ptr<f16>, #blocked1>
    %17 = tt.addptr %16, %15 : tensor<32x1x!tt.ptr<f16>, #blocked1>, tensor<32x1xi32, #blocked1>
    %18 = tt.broadcast %17 : tensor<32x1x!tt.ptr<f16>, #blocked1> -> tensor<32x32x!tt.ptr<f16>, #blocked1>
    %19 = arith.cmpi slt, %14, %cst_0 : tensor<32x1xi32, #blocked1>
    %20 = tt.broadcast %19 : tensor<32x1xi1, #blocked1> -> tensor<32x32xi1, #blocked1>
    %21 = tt.splat %arg1 : !tt.ptr<f16> -> tensor<32x1x!tt.ptr<f16>, #blocked>
    %22 = ttg.convert_layout %13 : tensor<64xi32, #blocked2> -> tensor<64xi32, #ttg.slice<{dim = 0, parent = #blocked3}>>
    %23 = tt.expand_dims %22 {axis = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 0, parent = #blocked3}>> -> tensor<1x64xi32, #blocked3>
    %24 = ttg.convert_layout %23 : tensor<1x64xi32, #blocked3> -> tensor<1x64xi32, #blocked>
    %25 = tt.broadcast %24 : tensor<1x64xi32, #blocked> -> tensor<32x64xi32, #blocked>
    %26 = arith.cmpi slt, %24, %cst_2 : tensor<1x64xi32, #blocked>
    %27 = tt.broadcast %26 : tensor<1x64xi1, #blocked> -> tensor<32x64xi1, #blocked>
    %28 = scf.for %arg4 = %c0_i32 to %c33_i32 step %c32_i32 iter_args(%arg5 = %cst_6) -> (tensor<32x64xf32, #mma>)  : i32 {
      %39 = tt.splat %arg4 : i32 -> tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked}>>
      %40 = tt.splat %arg4 : i32 -> tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked1}>>
      %41 = arith.addi %39, %3 : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked}>>
      %42 = arith.addi %40, %4 : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked1}>>
      %43 = tt.expand_dims %42 {axis = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked1}>> -> tensor<1x32xi32, #blocked1>
      %44 = tt.broadcast %43 : tensor<1x32xi32, #blocked1> -> tensor<32x32xi32, #blocked1>
      %45 = tt.addptr %18, %44 : tensor<32x32x!tt.ptr<f16>, #blocked1>, tensor<32x32xi32, #blocked1>
      %46 = arith.cmpi slt, %43, %cst_5 : tensor<1x32xi32, #blocked1>
      %47 = tt.broadcast %46 : tensor<1x32xi1, #blocked1> -> tensor<32x32xi1, #blocked1>
      %48 = arith.andi %20, %47 : tensor<32x32xi1, #blocked1>
      %49 = tt.load %45, %48, %cst_3 : tensor<32x32x!tt.ptr<f16>, #blocked1>
      %50 = tt.expand_dims %41 {axis = 1 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked}>> -> tensor<32x1xi32, #blocked>
      %51 = arith.muli %50, %cst_1 : tensor<32x1xi32, #blocked>
      %52 = tt.addptr %21, %51 : tensor<32x1x!tt.ptr<f16>, #blocked>, tensor<32x1xi32, #blocked>
      %53 = tt.broadcast %52 : tensor<32x1x!tt.ptr<f16>, #blocked> -> tensor<32x64x!tt.ptr<f16>, #blocked>
      %54 = tt.addptr %53, %25 : tensor<32x64x!tt.ptr<f16>, #blocked>, tensor<32x64xi32, #blocked>
      %55 = arith.cmpi slt, %50, %cst : tensor<32x1xi32, #blocked>
      %56 = tt.broadcast %55 : tensor<32x1xi1, #blocked> -> tensor<32x64xi1, #blocked>
      %57 = arith.andi %56, %27 : tensor<32x64xi1, #blocked>
      %58 = tt.load %54, %57, %cst_4 : tensor<32x64x!tt.ptr<f16>, #blocked>
      %59 = ttg.convert_layout %49 : tensor<32x32xf16, #blocked1> -> tensor<32x32xf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 2}>>
      %60 = ttg.convert_layout %58 : tensor<32x64xf16, #blocked> -> tensor<32x64xf16, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 2}>>
      %61 = tt.dot %59, %60, %arg5, inputPrecision = tf32 : tensor<32x32xf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 2}>> * tensor<32x64xf16, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 2}>> -> tensor<32x64xf32, #mma>
      scf.yield %61 : tensor<32x64xf32, #mma>
    }
    %29 = tt.expand_dims %8 {axis = 1 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked}>> -> tensor<32x1xi32, #blocked>
    %30 = arith.muli %29, %cst_1 : tensor<32x1xi32, #blocked>
    %31 = tt.splat %arg3 : !tt.ptr<f32> -> tensor<32x1x!tt.ptr<f32>, #blocked>
    %32 = tt.addptr %31, %30 : tensor<32x1x!tt.ptr<f32>, #blocked>, tensor<32x1xi32, #blocked>
    %33 = tt.broadcast %32 : tensor<32x1x!tt.ptr<f32>, #blocked> -> tensor<32x64x!tt.ptr<f32>, #blocked>
    %34 = tt.addptr %33, %25 : tensor<32x64x!tt.ptr<f32>, #blocked>, tensor<32x64xi32, #blocked>
    %35 = arith.cmpi slt, %29, %cst : tensor<32x1xi32, #blocked>
    %36 = tt.broadcast %35 : tensor<32x1xi1, #blocked> -> tensor<32x64xi1, #blocked>
    %37 = arith.andi %36, %27 : tensor<32x64xi1, #blocked>
    %38 = ttg.convert_layout %28 : tensor<32x64xf32, #mma> -> tensor<32x64xf32, #blocked>
    tt.store %34, %38, %37 : tensor<32x64x!tt.ptr<f32>, #blocked>
    tt.return
  }
}

