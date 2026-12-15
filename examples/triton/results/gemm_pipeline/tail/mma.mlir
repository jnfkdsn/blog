#blocked = #ttg.blocked<{sizePerThread = [4, 4], threadsPerWarp = [2, 16], warpsPerCTA = [4, 1], order = [1, 0]}>
#blocked1 = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 32], warpsPerCTA = [4, 1], order = [1, 0]}>
#blocked2 = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 32], warpsPerCTA = [2, 2], order = [1, 0]}>
#blocked3 = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
#blocked4 = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 32], warpsPerCTA = [1, 4], order = [0, 1]}>
#mma = #ttg.nvidia_mma<{versionMajor = 2, versionMinor = 0, warpsPerCTA = [1, 4], instrShape = [16, 8]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:89", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @matmul(%arg0: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %arg1: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %arg2: !tt.ptr<f32> {tt.divisibility = 16 : i32}, %arg3: !tt.ptr<f32> {tt.divisibility = 16 : i32}) attributes {noinline = false} {
    %cst = arith.constant dense<0.000000e+00> : tensor<32x64xf32, #blocked>
    %cst_0 = arith.constant dense<33> : tensor<1x32xi32, #blocked1>
    %c32_i32 = arith.constant 32 : i32
    %c64_i32 = arith.constant 64 : i32
    %cst_1 = arith.constant dense<0.000000e+00> : tensor<32x64xf16, #blocked2>
    %cst_2 = arith.constant dense<0.000000e+00> : tensor<32x32xf16, #blocked1>
    %c33_i32 = arith.constant 33 : i32
    %c0_i32 = arith.constant 0 : i32
    %cst_3 = arith.constant dense<65> : tensor<1x64xi32, #blocked2>
    %cst_4 = arith.constant dense<65> : tensor<32x1xi32, #blocked2>
    %cst_5 = arith.constant dense<33> : tensor<32x1xi32, #blocked1>
    %cst_6 = arith.constant dense<33> : tensor<32x1xi32, #blocked2>
    %0 = tt.get_program_id x : i32
    %1 = arith.muli %0, %c32_i32 : i32
    %2 = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked1}>>
    %3 = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked2}>>
    %4 = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked1}>>
    %5 = tt.splat %1 : i32 -> tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked1}>>
    %6 = tt.splat %1 : i32 -> tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked2}>>
    %7 = arith.addi %5, %2 : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked1}>>
    %8 = arith.addi %6, %3 : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked2}>>
    %9 = tt.get_program_id y : i32
    %10 = arith.muli %9, %c64_i32 : i32
    %11 = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #blocked3>
    %12 = tt.splat %10 : i32 -> tensor<64xi32, #blocked3>
    %13 = arith.addi %12, %11 : tensor<64xi32, #blocked3>
    %14 = scf.for %arg4 = %c0_i32 to %c33_i32 step %c32_i32 iter_args(%arg5 = %cst) -> (tensor<32x64xf32, #blocked>)  : i32 {
      %31 = tt.splat %arg4 : i32 -> tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked2}>>
      %32 = tt.splat %arg4 : i32 -> tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked1}>>
      %33 = arith.addi %31, %3 : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked2}>>
      %34 = arith.addi %32, %4 : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked1}>>
      %35 = tt.expand_dims %7 {axis = 1 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked1}>> -> tensor<32x1xi32, #blocked1>
      %36 = arith.muli %35, %cst_5 : tensor<32x1xi32, #blocked1>
      %37 = tt.splat %arg0 : !tt.ptr<f16> -> tensor<32x1x!tt.ptr<f16>, #blocked1>
      %38 = tt.addptr %37, %36 : tensor<32x1x!tt.ptr<f16>, #blocked1>, tensor<32x1xi32, #blocked1>
      %39 = tt.expand_dims %34 {axis = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked1}>> -> tensor<1x32xi32, #blocked1>
      %40 = tt.broadcast %38 : tensor<32x1x!tt.ptr<f16>, #blocked1> -> tensor<32x32x!tt.ptr<f16>, #blocked1>
      %41 = tt.broadcast %39 : tensor<1x32xi32, #blocked1> -> tensor<32x32xi32, #blocked1>
      %42 = tt.addptr %40, %41 : tensor<32x32x!tt.ptr<f16>, #blocked1>, tensor<32x32xi32, #blocked1>
      %43 = arith.cmpi slt, %35, %cst_5 : tensor<32x1xi32, #blocked1>
      %44 = arith.cmpi slt, %39, %cst_0 : tensor<1x32xi32, #blocked1>
      %45 = tt.broadcast %43 : tensor<32x1xi1, #blocked1> -> tensor<32x32xi1, #blocked1>
      %46 = tt.broadcast %44 : tensor<1x32xi1, #blocked1> -> tensor<32x32xi1, #blocked1>
      %47 = arith.andi %45, %46 : tensor<32x32xi1, #blocked1>
      %48 = tt.load %42, %47, %cst_2 : tensor<32x32x!tt.ptr<f16>, #blocked1>
      %49 = tt.expand_dims %33 {axis = 1 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked2}>> -> tensor<32x1xi32, #blocked2>
      %50 = arith.muli %49, %cst_4 : tensor<32x1xi32, #blocked2>
      %51 = tt.splat %arg1 : !tt.ptr<f16> -> tensor<32x1x!tt.ptr<f16>, #blocked2>
      %52 = tt.addptr %51, %50 : tensor<32x1x!tt.ptr<f16>, #blocked2>, tensor<32x1xi32, #blocked2>
      %53 = ttg.convert_layout %13 : tensor<64xi32, #blocked3> -> tensor<64xi32, #ttg.slice<{dim = 0, parent = #blocked4}>>
      %54 = tt.expand_dims %53 {axis = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 0, parent = #blocked4}>> -> tensor<1x64xi32, #blocked4>
      %55 = ttg.convert_layout %54 : tensor<1x64xi32, #blocked4> -> tensor<1x64xi32, #blocked2>
      %56 = tt.broadcast %52 : tensor<32x1x!tt.ptr<f16>, #blocked2> -> tensor<32x64x!tt.ptr<f16>, #blocked2>
      %57 = tt.broadcast %55 : tensor<1x64xi32, #blocked2> -> tensor<32x64xi32, #blocked2>
      %58 = tt.addptr %56, %57 : tensor<32x64x!tt.ptr<f16>, #blocked2>, tensor<32x64xi32, #blocked2>
      %59 = arith.cmpi slt, %49, %cst_6 : tensor<32x1xi32, #blocked2>
      %60 = arith.cmpi slt, %55, %cst_3 : tensor<1x64xi32, #blocked2>
      %61 = tt.broadcast %59 : tensor<32x1xi1, #blocked2> -> tensor<32x64xi1, #blocked2>
      %62 = tt.broadcast %60 : tensor<1x64xi1, #blocked2> -> tensor<32x64xi1, #blocked2>
      %63 = arith.andi %61, %62 : tensor<32x64xi1, #blocked2>
      %64 = tt.load %58, %63, %cst_1 : tensor<32x64x!tt.ptr<f16>, #blocked2>
      %65 = ttg.convert_layout %48 : tensor<32x32xf16, #blocked1> -> tensor<32x32xf16, #ttg.dot_op<{opIdx = 0, parent = #blocked}>>
      %66 = ttg.convert_layout %64 : tensor<32x64xf16, #blocked2> -> tensor<32x64xf16, #ttg.dot_op<{opIdx = 1, parent = #blocked}>>
      %67 = ttg.convert_layout %arg5 : tensor<32x64xf32, #blocked> -> tensor<32x64xf32, #mma>
      %68 = ttg.convert_layout %65 : tensor<32x32xf16, #ttg.dot_op<{opIdx = 0, parent = #blocked}>> -> tensor<32x32xf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 2}>>
      %69 = ttg.convert_layout %66 : tensor<32x64xf16, #ttg.dot_op<{opIdx = 1, parent = #blocked}>> -> tensor<32x64xf16, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 2}>>
      %70 = tt.dot %68, %69, %67, inputPrecision = tf32 : tensor<32x32xf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 2}>> * tensor<32x64xf16, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 2}>> -> tensor<32x64xf32, #mma>
      %71 = ttg.convert_layout %70 : tensor<32x64xf32, #mma> -> tensor<32x64xf32, #blocked>
      scf.yield %71 : tensor<32x64xf32, #blocked>
    }
    %15 = tt.expand_dims %8 {axis = 1 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked2}>> -> tensor<32x1xi32, #blocked2>
    %16 = arith.muli %15, %cst_4 : tensor<32x1xi32, #blocked2>
    %17 = tt.splat %arg3 : !tt.ptr<f32> -> tensor<32x1x!tt.ptr<f32>, #blocked2>
    %18 = tt.addptr %17, %16 : tensor<32x1x!tt.ptr<f32>, #blocked2>, tensor<32x1xi32, #blocked2>
    %19 = ttg.convert_layout %13 : tensor<64xi32, #blocked3> -> tensor<64xi32, #ttg.slice<{dim = 0, parent = #blocked4}>>
    %20 = tt.expand_dims %19 {axis = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 0, parent = #blocked4}>> -> tensor<1x64xi32, #blocked4>
    %21 = ttg.convert_layout %20 : tensor<1x64xi32, #blocked4> -> tensor<1x64xi32, #blocked2>
    %22 = tt.broadcast %18 : tensor<32x1x!tt.ptr<f32>, #blocked2> -> tensor<32x64x!tt.ptr<f32>, #blocked2>
    %23 = tt.broadcast %21 : tensor<1x64xi32, #blocked2> -> tensor<32x64xi32, #blocked2>
    %24 = tt.addptr %22, %23 : tensor<32x64x!tt.ptr<f32>, #blocked2>, tensor<32x64xi32, #blocked2>
    %25 = arith.cmpi slt, %15, %cst_6 : tensor<32x1xi32, #blocked2>
    %26 = arith.cmpi slt, %21, %cst_3 : tensor<1x64xi32, #blocked2>
    %27 = tt.broadcast %25 : tensor<32x1xi1, #blocked2> -> tensor<32x64xi1, #blocked2>
    %28 = tt.broadcast %26 : tensor<1x64xi1, #blocked2> -> tensor<32x64xi1, #blocked2>
    %29 = arith.andi %27, %28 : tensor<32x64xi1, #blocked2>
    %30 = ttg.convert_layout %14 : tensor<32x64xf32, #blocked> -> tensor<32x64xf32, #blocked2>
    tt.store %24, %30, %29 : tensor<32x64x!tt.ptr<f32>, #blocked2>
    tt.return
  }
}

