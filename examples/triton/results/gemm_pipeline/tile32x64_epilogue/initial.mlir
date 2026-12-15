#blocked = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
#blocked1 = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 32], warpsPerCTA = [2, 2], order = [1, 0]}>
#blocked2 = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 32], warpsPerCTA = [4, 1], order = [1, 0]}>
#blocked3 = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [32, 1], warpsPerCTA = [4, 1], order = [1, 0]}>
#blocked4 = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [32, 1], warpsPerCTA = [4, 1], order = [0, 1]}>
#blocked5 = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 32], warpsPerCTA = [1, 4], order = [0, 1]}>
#blocked6 = #ttg.blocked<{sizePerThread = [4, 4], threadsPerWarp = [2, 16], warpsPerCTA = [4, 1], order = [1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:89", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @matmul(%arg0: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %arg1: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %arg2: !tt.ptr<f32> {tt.divisibility = 16 : i32}, %arg3: !tt.ptr<f32> {tt.divisibility = 16 : i32}) attributes {noinline = false} {
    %cst = arith.constant dense<0.000000e+00> : tensor<64xf32, #blocked>
    %cst_0 = arith.constant dense<0.000000e+00> : tensor<32x64xf16, #blocked1>
    %cst_1 = arith.constant dense<0.000000e+00> : tensor<32x32xf16, #blocked2>
    %c128_i32 = arith.constant 128 : i32
    %c0_i32 = arith.constant 0 : i32
    %cst_2 = arith.constant dense<128> : tensor<64xi32, #blocked>
    %cst_3 = arith.constant dense<128> : tensor<1x64xi32, #blocked1>
    %cst_4 = arith.constant dense<128> : tensor<1x32xi32, #blocked2>
    %cst_5 = arith.constant dense<64> : tensor<32x1xi32, #blocked3>
    %cst_6 = arith.constant dense<128> : tensor<32x1xi32, #blocked3>
    %cst_7 = arith.constant dense<0.000000e+00> : tensor<32x64xf32, #blocked1>
    %c64_i32 = arith.constant 64 : i32
    %c32_i32 = arith.constant 32 : i32
    %0 = tt.get_program_id x : i32
    %1 = arith.muli %0, %c32_i32 : i32
    %2 = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32, #blocked>
    %3 = tt.splat %1 : i32 -> tensor<32xi32, #blocked>
    %4 = arith.addi %3, %2 : tensor<32xi32, #blocked>
    %5 = tt.get_program_id y : i32
    %6 = arith.muli %5, %c64_i32 : i32
    %7 = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #blocked>
    %8 = tt.splat %6 : i32 -> tensor<64xi32, #blocked>
    %9 = arith.addi %8, %7 : tensor<64xi32, #blocked>
    %10 = scf.for %arg4 = %c0_i32 to %c128_i32 step %c32_i32 iter_args(%arg5 = %cst_7) -> (tensor<32x64xf32, #blocked1>)  : i32 {
      %40 = tt.splat %arg4 : i32 -> tensor<32xi32, #blocked>
      %41 = arith.addi %40, %2 : tensor<32xi32, #blocked>
      %42 = ttg.convert_layout %4 : tensor<32xi32, #blocked> -> tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked4}>>
      %43 = tt.expand_dims %42 {axis = 1 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked4}>> -> tensor<32x1xi32, #blocked4>
      %44 = ttg.convert_layout %43 : tensor<32x1xi32, #blocked4> -> tensor<32x1xi32, #blocked3>
      %45 = arith.muli %44, %cst_6 : tensor<32x1xi32, #blocked3>
      %46 = tt.splat %arg0 : !tt.ptr<f16> -> tensor<32x1x!tt.ptr<f16>, #blocked3>
      %47 = tt.addptr %46, %45 : tensor<32x1x!tt.ptr<f16>, #blocked3>, tensor<32x1xi32, #blocked3>
      %48 = ttg.convert_layout %41 : tensor<32xi32, #blocked> -> tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked5}>>
      %49 = tt.expand_dims %48 {axis = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked5}>> -> tensor<1x32xi32, #blocked5>
      %50 = ttg.convert_layout %49 : tensor<1x32xi32, #blocked5> -> tensor<1x32xi32, #blocked2>
      %51 = tt.broadcast %47 : tensor<32x1x!tt.ptr<f16>, #blocked3> -> tensor<32x32x!tt.ptr<f16>, #blocked3>
      %52 = ttg.convert_layout %51 : tensor<32x32x!tt.ptr<f16>, #blocked3> -> tensor<32x32x!tt.ptr<f16>, #blocked2>
      %53 = tt.broadcast %50 : tensor<1x32xi32, #blocked2> -> tensor<32x32xi32, #blocked2>
      %54 = tt.addptr %52, %53 : tensor<32x32x!tt.ptr<f16>, #blocked2>, tensor<32x32xi32, #blocked2>
      %55 = arith.cmpi slt, %44, %cst_5 : tensor<32x1xi32, #blocked3>
      %56 = arith.cmpi slt, %50, %cst_4 : tensor<1x32xi32, #blocked2>
      %57 = tt.broadcast %55 : tensor<32x1xi1, #blocked3> -> tensor<32x32xi1, #blocked3>
      %58 = ttg.convert_layout %57 : tensor<32x32xi1, #blocked3> -> tensor<32x32xi1, #blocked2>
      %59 = tt.broadcast %56 : tensor<1x32xi1, #blocked2> -> tensor<32x32xi1, #blocked2>
      %60 = arith.andi %58, %59 : tensor<32x32xi1, #blocked2>
      %61 = tt.load %54, %60, %cst_1 : tensor<32x32x!tt.ptr<f16>, #blocked2>
      %62 = ttg.convert_layout %41 : tensor<32xi32, #blocked> -> tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked4}>>
      %63 = tt.expand_dims %62 {axis = 1 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked4}>> -> tensor<32x1xi32, #blocked4>
      %64 = ttg.convert_layout %63 : tensor<32x1xi32, #blocked4> -> tensor<32x1xi32, #blocked3>
      %65 = arith.muli %64, %cst_6 : tensor<32x1xi32, #blocked3>
      %66 = tt.splat %arg1 : !tt.ptr<f16> -> tensor<32x1x!tt.ptr<f16>, #blocked3>
      %67 = tt.addptr %66, %65 : tensor<32x1x!tt.ptr<f16>, #blocked3>, tensor<32x1xi32, #blocked3>
      %68 = ttg.convert_layout %9 : tensor<64xi32, #blocked> -> tensor<64xi32, #ttg.slice<{dim = 0, parent = #blocked5}>>
      %69 = tt.expand_dims %68 {axis = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 0, parent = #blocked5}>> -> tensor<1x64xi32, #blocked5>
      %70 = ttg.convert_layout %69 : tensor<1x64xi32, #blocked5> -> tensor<1x64xi32, #blocked1>
      %71 = tt.broadcast %67 : tensor<32x1x!tt.ptr<f16>, #blocked3> -> tensor<32x64x!tt.ptr<f16>, #blocked3>
      %72 = ttg.convert_layout %71 : tensor<32x64x!tt.ptr<f16>, #blocked3> -> tensor<32x64x!tt.ptr<f16>, #blocked1>
      %73 = tt.broadcast %70 : tensor<1x64xi32, #blocked1> -> tensor<32x64xi32, #blocked1>
      %74 = tt.addptr %72, %73 : tensor<32x64x!tt.ptr<f16>, #blocked1>, tensor<32x64xi32, #blocked1>
      %75 = arith.cmpi slt, %64, %cst_6 : tensor<32x1xi32, #blocked3>
      %76 = arith.cmpi slt, %70, %cst_3 : tensor<1x64xi32, #blocked1>
      %77 = tt.broadcast %75 : tensor<32x1xi1, #blocked3> -> tensor<32x64xi1, #blocked3>
      %78 = ttg.convert_layout %77 : tensor<32x64xi1, #blocked3> -> tensor<32x64xi1, #blocked1>
      %79 = tt.broadcast %76 : tensor<1x64xi1, #blocked1> -> tensor<32x64xi1, #blocked1>
      %80 = arith.andi %78, %79 : tensor<32x64xi1, #blocked1>
      %81 = tt.load %74, %80, %cst_0 : tensor<32x64x!tt.ptr<f16>, #blocked1>
      %82 = ttg.convert_layout %61 : tensor<32x32xf16, #blocked2> -> tensor<32x32xf16, #ttg.dot_op<{opIdx = 0, parent = #blocked6}>>
      %83 = ttg.convert_layout %81 : tensor<32x64xf16, #blocked1> -> tensor<32x64xf16, #ttg.dot_op<{opIdx = 1, parent = #blocked6}>>
      %84 = ttg.convert_layout %arg5 : tensor<32x64xf32, #blocked1> -> tensor<32x64xf32, #blocked6>
      %85 = tt.dot %82, %83, %84, inputPrecision = tf32 : tensor<32x32xf16, #ttg.dot_op<{opIdx = 0, parent = #blocked6}>> * tensor<32x64xf16, #ttg.dot_op<{opIdx = 1, parent = #blocked6}>> -> tensor<32x64xf32, #blocked6>
      %86 = ttg.convert_layout %85 : tensor<32x64xf32, #blocked6> -> tensor<32x64xf32, #blocked1>
      scf.yield %86 : tensor<32x64xf32, #blocked1>
    }
    %11 = tt.splat %arg2 : !tt.ptr<f32> -> tensor<64x!tt.ptr<f32>, #blocked>
    %12 = tt.addptr %11, %9 : tensor<64x!tt.ptr<f32>, #blocked>, tensor<64xi32, #blocked>
    %13 = arith.cmpi slt, %9, %cst_2 : tensor<64xi32, #blocked>
    %14 = tt.load %12, %13, %cst : tensor<64x!tt.ptr<f32>, #blocked>
    %15 = ttg.convert_layout %14 : tensor<64xf32, #blocked> -> tensor<64xf32, #ttg.slice<{dim = 0, parent = #blocked5}>>
    %16 = tt.expand_dims %15 {axis = 0 : i32} : tensor<64xf32, #ttg.slice<{dim = 0, parent = #blocked5}>> -> tensor<1x64xf32, #blocked5>
    %17 = ttg.convert_layout %16 : tensor<1x64xf32, #blocked5> -> tensor<1x64xf32, #blocked1>
    %18 = tt.broadcast %17 : tensor<1x64xf32, #blocked1> -> tensor<32x64xf32, #blocked1>
    %19 = arith.addf %10, %18 : tensor<32x64xf32, #blocked1>
    %20 = arith.maxnumf %19, %cst_7 : tensor<32x64xf32, #blocked1>
    %21 = ttg.convert_layout %4 : tensor<32xi32, #blocked> -> tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked4}>>
    %22 = tt.expand_dims %21 {axis = 1 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked4}>> -> tensor<32x1xi32, #blocked4>
    %23 = ttg.convert_layout %22 : tensor<32x1xi32, #blocked4> -> tensor<32x1xi32, #blocked3>
    %24 = arith.muli %23, %cst_6 : tensor<32x1xi32, #blocked3>
    %25 = tt.splat %arg3 : !tt.ptr<f32> -> tensor<32x1x!tt.ptr<f32>, #blocked3>
    %26 = tt.addptr %25, %24 : tensor<32x1x!tt.ptr<f32>, #blocked3>, tensor<32x1xi32, #blocked3>
    %27 = ttg.convert_layout %9 : tensor<64xi32, #blocked> -> tensor<64xi32, #ttg.slice<{dim = 0, parent = #blocked5}>>
    %28 = tt.expand_dims %27 {axis = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 0, parent = #blocked5}>> -> tensor<1x64xi32, #blocked5>
    %29 = ttg.convert_layout %28 : tensor<1x64xi32, #blocked5> -> tensor<1x64xi32, #blocked1>
    %30 = tt.broadcast %26 : tensor<32x1x!tt.ptr<f32>, #blocked3> -> tensor<32x64x!tt.ptr<f32>, #blocked3>
    %31 = ttg.convert_layout %30 : tensor<32x64x!tt.ptr<f32>, #blocked3> -> tensor<32x64x!tt.ptr<f32>, #blocked1>
    %32 = tt.broadcast %29 : tensor<1x64xi32, #blocked1> -> tensor<32x64xi32, #blocked1>
    %33 = tt.addptr %31, %32 : tensor<32x64x!tt.ptr<f32>, #blocked1>, tensor<32x64xi32, #blocked1>
    %34 = arith.cmpi slt, %23, %cst_5 : tensor<32x1xi32, #blocked3>
    %35 = arith.cmpi slt, %29, %cst_3 : tensor<1x64xi32, #blocked1>
    %36 = tt.broadcast %34 : tensor<32x1xi1, #blocked3> -> tensor<32x64xi1, #blocked3>
    %37 = ttg.convert_layout %36 : tensor<32x64xi1, #blocked3> -> tensor<32x64xi1, #blocked1>
    %38 = tt.broadcast %35 : tensor<1x64xi1, #blocked1> -> tensor<32x64xi1, #blocked1>
    %39 = arith.andi %37, %38 : tensor<32x64xi1, #blocked1>
    tt.store %33, %20, %39 : tensor<32x64x!tt.ptr<f32>, #blocked1>
    tt.return
  }
}

