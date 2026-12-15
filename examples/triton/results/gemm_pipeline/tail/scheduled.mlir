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
      %45 = tt.splat %arg4 : i32 -> tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked}>>
      %46 = tt.splat %arg4 : i32 -> tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked1}>>
      %47 = arith.addi %45, %3 : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked}>>
      %48 = arith.addi %46, %4 : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked1}>>
      %49 = tt.expand_dims %48 {axis = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked1}>> -> tensor<1x32xi32, #blocked1>
      %50 = tt.broadcast %49 : tensor<1x32xi32, #blocked1> -> tensor<32x32xi32, #blocked1>
      %51 = tt.addptr %18, %50 : tensor<32x32x!tt.ptr<f16>, #blocked1>, tensor<32x32xi32, #blocked1>
      %52 = arith.cmpi slt, %49, %cst_5 : tensor<1x32xi32, #blocked1>
      %53 = tt.broadcast %52 : tensor<1x32xi1, #blocked1> -> tensor<32x32xi1, #blocked1>
      %54 = arith.andi %20, %53 : tensor<32x32xi1, #blocked1>
      %55 = tt.load %51, %54, %cst_3 : tensor<32x32x!tt.ptr<f16>, #blocked1>
      %56 = tt.expand_dims %47 {axis = 1 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked}>> -> tensor<32x1xi32, #blocked>
      %57 = arith.muli %56, %cst_1 : tensor<32x1xi32, #blocked>
      %58 = tt.addptr %21, %57 : tensor<32x1x!tt.ptr<f16>, #blocked>, tensor<32x1xi32, #blocked>
      %59 = tt.broadcast %58 : tensor<32x1x!tt.ptr<f16>, #blocked> -> tensor<32x64x!tt.ptr<f16>, #blocked>
      %60 = tt.addptr %59, %25 : tensor<32x64x!tt.ptr<f16>, #blocked>, tensor<32x64xi32, #blocked>
      %61 = arith.cmpi slt, %56, %cst : tensor<32x1xi32, #blocked>
      %62 = tt.broadcast %61 : tensor<32x1xi1, #blocked> -> tensor<32x64xi1, #blocked>
      %63 = arith.andi %62, %27 : tensor<32x64xi1, #blocked>
      %64 = tt.load %60, %63, %cst_4 : tensor<32x64x!tt.ptr<f16>, #blocked>
      %65 = ttg.convert_layout %55 : tensor<32x32xf16, #blocked1> -> tensor<32x32xf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 2}>>
      %66 = ttg.convert_layout %64 : tensor<32x64xf16, #blocked> -> tensor<32x64xf16, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 2}>>
      %67 = tt.dot %65, %66, %arg5, inputPrecision = tf32 : tensor<32x32xf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 2}>> * tensor<32x64xf16, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 2}>> -> tensor<32x64xf32, #mma>
      scf.yield %67 : tensor<32x64xf32, #mma>
    }
    %29 = tt.expand_dims %8 {axis = 1 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked}>> -> tensor<32x1xi32, #blocked>
    %30 = arith.muli %29, %cst_1 : tensor<32x1xi32, #blocked>
    %31 = tt.splat %arg3 : !tt.ptr<f32> -> tensor<32x1x!tt.ptr<f32>, #blocked>
    %32 = tt.addptr %31, %30 : tensor<32x1x!tt.ptr<f32>, #blocked>, tensor<32x1xi32, #blocked>
    %33 = ttg.convert_layout %13 : tensor<64xi32, #blocked2> -> tensor<64xi32, #ttg.slice<{dim = 0, parent = #blocked3}>>
    %34 = tt.expand_dims %33 {axis = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 0, parent = #blocked3}>> -> tensor<1x64xi32, #blocked3>
    %35 = ttg.convert_layout %34 : tensor<1x64xi32, #blocked3> -> tensor<1x64xi32, #blocked>
    %36 = tt.broadcast %32 : tensor<32x1x!tt.ptr<f32>, #blocked> -> tensor<32x64x!tt.ptr<f32>, #blocked>
    %37 = tt.broadcast %35 : tensor<1x64xi32, #blocked> -> tensor<32x64xi32, #blocked>
    %38 = tt.addptr %36, %37 : tensor<32x64x!tt.ptr<f32>, #blocked>, tensor<32x64xi32, #blocked>
    %39 = arith.cmpi slt, %29, %cst : tensor<32x1xi32, #blocked>
    %40 = arith.cmpi slt, %35, %cst_2 : tensor<1x64xi32, #blocked>
    %41 = tt.broadcast %39 : tensor<32x1xi1, #blocked> -> tensor<32x64xi1, #blocked>
    %42 = tt.broadcast %40 : tensor<1x64xi1, #blocked> -> tensor<32x64xi1, #blocked>
    %43 = arith.andi %41, %42 : tensor<32x64xi1, #blocked>
    %44 = ttg.convert_layout %28 : tensor<32x64xf32, #mma> -> tensor<32x64xf32, #blocked>
    tt.store %38, %44, %43 : tensor<32x64x!tt.ptr<f32>, #blocked>
    tt.return
  }
}

