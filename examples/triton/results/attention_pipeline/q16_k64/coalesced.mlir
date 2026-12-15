#blocked = #ttg.blocked<{sizePerThread = [2, 2], threadsPerWarp = [1, 32], warpsPerCTA = [4, 1], order = [1, 0]}>
#blocked1 = #ttg.blocked<{sizePerThread = [2, 2], threadsPerWarp = [2, 16], warpsPerCTA = [4, 1], order = [1, 0]}>
#blocked2 = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [8, 4], warpsPerCTA = [4, 1], order = [1, 0]}>
#blocked3 = #ttg.blocked<{sizePerThread = [8, 1], threadsPerWarp = [4, 8], warpsPerCTA = [1, 4], order = [0, 1]}>
#blocked4 = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [4, 8], warpsPerCTA = [4, 1], order = [1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:89", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @attention(%arg0: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %arg1: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %arg2: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %arg3: !tt.ptr<f32> {tt.divisibility = 16 : i32}) attributes {noinline = false} {
    %cst = arith.constant dense<0xFF800000> : tensor<16xf32, #ttg.slice<{dim = 1, parent = #blocked}>>
    %cst_0 = arith.constant dense<0.000000e+00> : tensor<16xf32, #ttg.slice<{dim = 1, parent = #blocked}>>
    %cst_1 = arith.constant dense<0.000000e+00> : tensor<16x32xf32, #blocked1>
    %cst_2 = arith.constant dense<0.255034864> : tensor<16x64xf32, #blocked>
    %cst_3 = arith.constant dense<0xFF800000> : tensor<16x64xf32, #blocked>
    %c0_i32 = arith.constant 0 : i32
    %c128_i32 = arith.constant 128 : i32
    %c64_i32 = arith.constant 64 : i32
    %cst_4 = arith.constant dense<0.000000e+00> : tensor<64x32xf16, #blocked2>
    %cst_5 = arith.constant dense<0.000000e+00> : tensor<16x64xf32, #blocked>
    %cst_6 = arith.constant dense<0.000000e+00> : tensor<32x64xf16, #blocked3>
    %cst_7 = arith.constant dense<0.000000e+00> : tensor<16x32xf16, #blocked4>
    %c16_i32 = arith.constant 16 : i32
    %cst_8 = arith.constant dense<32> : tensor<16x1xi32, #blocked4>
    %cst_9 = arith.constant dense<128> : tensor<16x1xi32, #blocked4>
    %cst_10 = arith.constant dense<32> : tensor<1x64xi32, #blocked3>
    %cst_11 = arith.constant dense<128> : tensor<1x64xi32, #blocked3>
    %cst_12 = arith.constant dense<128> : tensor<1x64xi32, #blocked>
    %cst_13 = arith.constant dense<128> : tensor<64x1xi32, #blocked2>
    %cst_14 = arith.constant dense<32> : tensor<64x1xi32, #blocked2>
    %0 = tt.get_program_id x : i32
    %1 = arith.muli %0, %c16_i32 : i32
    %2 = tt.make_range {end = 16 : i32, start = 0 : i32} : tensor<16xi32, #ttg.slice<{dim = 1, parent = #blocked4}>>
    %3 = tt.make_range {end = 16 : i32, start = 0 : i32} : tensor<16xi32, #ttg.slice<{dim = 1, parent = #blocked4}>>
    %4 = tt.splat %1 : i32 -> tensor<16xi32, #ttg.slice<{dim = 1, parent = #blocked4}>>
    %5 = tt.splat %1 : i32 -> tensor<16xi32, #ttg.slice<{dim = 1, parent = #blocked4}>>
    %6 = arith.addi %4, %2 : tensor<16xi32, #ttg.slice<{dim = 1, parent = #blocked4}>>
    %7 = arith.addi %5, %3 : tensor<16xi32, #ttg.slice<{dim = 1, parent = #blocked4}>>
    %8 = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 0, parent = #blocked3}>>
    %9 = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 0, parent = #blocked}>>
    %10 = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 1, parent = #blocked2}>>
    %11 = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 1, parent = #blocked2}>>
    %12 = tt.expand_dims %6 {axis = 1 : i32} : tensor<16xi32, #ttg.slice<{dim = 1, parent = #blocked4}>> -> tensor<16x1xi32, #blocked4>
    %13 = tt.expand_dims %7 {axis = 1 : i32} : tensor<16xi32, #ttg.slice<{dim = 1, parent = #blocked4}>> -> tensor<16x1xi32, #blocked4>
    %14 = arith.muli %12, %cst_8 : tensor<16x1xi32, #blocked4>
    %15 = tt.splat %arg0 : !tt.ptr<f16> -> tensor<16x1x!tt.ptr<f16>, #blocked4>
    %16 = tt.addptr %15, %14 : tensor<16x1x!tt.ptr<f16>, #blocked4>, tensor<16x1xi32, #blocked4>
    %17 = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked4}>>
    %18 = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked2}>>
    %19 = tt.expand_dims %17 {axis = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked4}>> -> tensor<1x32xi32, #blocked4>
    %20 = tt.expand_dims %18 {axis = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked2}>> -> tensor<1x32xi32, #blocked2>
    %21 = tt.broadcast %16 : tensor<16x1x!tt.ptr<f16>, #blocked4> -> tensor<16x32x!tt.ptr<f16>, #blocked4>
    %22 = tt.broadcast %19 : tensor<1x32xi32, #blocked4> -> tensor<16x32xi32, #blocked4>
    %23 = tt.addptr %21, %22 : tensor<16x32x!tt.ptr<f16>, #blocked4>, tensor<16x32xi32, #blocked4>
    %24 = arith.cmpi slt, %13, %cst_9 : tensor<16x1xi32, #blocked4>
    %25 = tt.broadcast %24 : tensor<16x1xi1, #blocked4> -> tensor<16x32xi1, #blocked4>
    %26 = tt.load %23, %25, %cst_7 : tensor<16x32x!tt.ptr<f16>, #blocked4>
    %27:3 = scf.for %arg4 = %c0_i32 to %c128_i32 step %c64_i32 iter_args(%arg5 = %cst, %arg6 = %cst_0, %arg7 = %cst_1) -> (tensor<16xf32, #ttg.slice<{dim = 1, parent = #blocked}>>, tensor<16xf32, #ttg.slice<{dim = 1, parent = #blocked}>>, tensor<16x32xf32, #blocked1>)  : i32 {
      %37 = tt.splat %arg4 : i32 -> tensor<64xi32, #ttg.slice<{dim = 0, parent = #blocked3}>>
      %38 = tt.splat %arg4 : i32 -> tensor<64xi32, #ttg.slice<{dim = 0, parent = #blocked}>>
      %39 = tt.splat %arg4 : i32 -> tensor<64xi32, #ttg.slice<{dim = 1, parent = #blocked2}>>
      %40 = tt.splat %arg4 : i32 -> tensor<64xi32, #ttg.slice<{dim = 1, parent = #blocked2}>>
      %41 = arith.addi %37, %8 : tensor<64xi32, #ttg.slice<{dim = 0, parent = #blocked3}>>
      %42 = arith.addi %38, %9 : tensor<64xi32, #ttg.slice<{dim = 0, parent = #blocked}>>
      %43 = arith.addi %39, %10 : tensor<64xi32, #ttg.slice<{dim = 1, parent = #blocked2}>>
      %44 = arith.addi %40, %11 : tensor<64xi32, #ttg.slice<{dim = 1, parent = #blocked2}>>
      %45 = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked3}>>
      %46 = tt.expand_dims %45 {axis = 1 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked3}>> -> tensor<32x1xi32, #blocked3>
      %47 = tt.splat %arg1 : !tt.ptr<f16> -> tensor<32x1x!tt.ptr<f16>, #blocked3>
      %48 = tt.addptr %47, %46 : tensor<32x1x!tt.ptr<f16>, #blocked3>, tensor<32x1xi32, #blocked3>
      %49 = tt.expand_dims %41 {axis = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 0, parent = #blocked3}>> -> tensor<1x64xi32, #blocked3>
      %50 = tt.expand_dims %42 {axis = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 0, parent = #blocked}>> -> tensor<1x64xi32, #blocked>
      %51 = arith.muli %49, %cst_10 : tensor<1x64xi32, #blocked3>
      %52 = tt.broadcast %48 : tensor<32x1x!tt.ptr<f16>, #blocked3> -> tensor<32x64x!tt.ptr<f16>, #blocked3>
      %53 = tt.broadcast %51 : tensor<1x64xi32, #blocked3> -> tensor<32x64xi32, #blocked3>
      %54 = tt.addptr %52, %53 : tensor<32x64x!tt.ptr<f16>, #blocked3>, tensor<32x64xi32, #blocked3>
      %55 = arith.cmpi slt, %49, %cst_11 : tensor<1x64xi32, #blocked3>
      %56 = arith.cmpi slt, %50, %cst_12 : tensor<1x64xi32, #blocked>
      %57 = tt.broadcast %55 : tensor<1x64xi1, #blocked3> -> tensor<32x64xi1, #blocked3>
      %58 = tt.load %54, %57, %cst_6 : tensor<32x64x!tt.ptr<f16>, #blocked3>
      %59 = ttg.convert_layout %26 : tensor<16x32xf16, #blocked4> -> tensor<16x32xf16, #ttg.dot_op<{opIdx = 0, parent = #blocked}>>
      %60 = ttg.convert_layout %58 : tensor<32x64xf16, #blocked3> -> tensor<32x64xf16, #ttg.dot_op<{opIdx = 1, parent = #blocked}>>
      %61 = tt.dot %59, %60, %cst_5, inputPrecision = tf32 : tensor<16x32xf16, #ttg.dot_op<{opIdx = 0, parent = #blocked}>> * tensor<32x64xf16, #ttg.dot_op<{opIdx = 1, parent = #blocked}>> -> tensor<16x64xf32, #blocked>
      %62 = arith.mulf %61, %cst_2 : tensor<16x64xf32, #blocked>
      %63 = tt.broadcast %56 : tensor<1x64xi1, #blocked> -> tensor<16x64xi1, #blocked>
      %64 = arith.select %63, %62, %cst_3 : tensor<16x64xi1, #blocked>, tensor<16x64xf32, #blocked>
      %65 = "tt.reduce"(%64) <{axis = 1 : i32}> ({
      ^bb0(%arg8: f32, %arg9: f32):
        %95 = arith.maxnumf %arg8, %arg9 : f32
        tt.reduce.return %95 : f32
      }) : (tensor<16x64xf32, #blocked>) -> tensor<16xf32, #ttg.slice<{dim = 1, parent = #blocked}>>
      %66 = arith.maxnumf %arg5, %65 : tensor<16xf32, #ttg.slice<{dim = 1, parent = #blocked}>>
      %67 = arith.subf %arg5, %66 : tensor<16xf32, #ttg.slice<{dim = 1, parent = #blocked}>>
      %68 = math.exp2 %67 : tensor<16xf32, #ttg.slice<{dim = 1, parent = #blocked}>>
      %69 = tt.expand_dims %66 {axis = 1 : i32} : tensor<16xf32, #ttg.slice<{dim = 1, parent = #blocked}>> -> tensor<16x1xf32, #blocked>
      %70 = tt.broadcast %69 : tensor<16x1xf32, #blocked> -> tensor<16x64xf32, #blocked>
      %71 = arith.subf %64, %70 : tensor<16x64xf32, #blocked>
      %72 = math.exp2 %71 : tensor<16x64xf32, #blocked>
      %73 = tt.expand_dims %43 {axis = 1 : i32} : tensor<64xi32, #ttg.slice<{dim = 1, parent = #blocked2}>> -> tensor<64x1xi32, #blocked2>
      %74 = tt.expand_dims %44 {axis = 1 : i32} : tensor<64xi32, #ttg.slice<{dim = 1, parent = #blocked2}>> -> tensor<64x1xi32, #blocked2>
      %75 = arith.muli %73, %cst_14 : tensor<64x1xi32, #blocked2>
      %76 = tt.splat %arg2 : !tt.ptr<f16> -> tensor<64x1x!tt.ptr<f16>, #blocked2>
      %77 = tt.addptr %76, %75 : tensor<64x1x!tt.ptr<f16>, #blocked2>, tensor<64x1xi32, #blocked2>
      %78 = tt.broadcast %77 : tensor<64x1x!tt.ptr<f16>, #blocked2> -> tensor<64x32x!tt.ptr<f16>, #blocked2>
      %79 = tt.broadcast %20 : tensor<1x32xi32, #blocked2> -> tensor<64x32xi32, #blocked2>
      %80 = tt.addptr %78, %79 : tensor<64x32x!tt.ptr<f16>, #blocked2>, tensor<64x32xi32, #blocked2>
      %81 = arith.cmpi slt, %74, %cst_13 : tensor<64x1xi32, #blocked2>
      %82 = tt.broadcast %81 : tensor<64x1xi1, #blocked2> -> tensor<64x32xi1, #blocked2>
      %83 = tt.load %80, %82, %cst_4 : tensor<64x32x!tt.ptr<f16>, #blocked2>
      %84 = tt.expand_dims %68 {axis = 1 : i32} : tensor<16xf32, #ttg.slice<{dim = 1, parent = #blocked}>> -> tensor<16x1xf32, #blocked>
      %85 = ttg.convert_layout %84 : tensor<16x1xf32, #blocked> -> tensor<16x1xf32, #blocked1>
      %86 = tt.broadcast %85 : tensor<16x1xf32, #blocked1> -> tensor<16x32xf32, #blocked1>
      %87 = arith.mulf %arg7, %86 : tensor<16x32xf32, #blocked1>
      %88 = arith.truncf %72 : tensor<16x64xf32, #blocked> to tensor<16x64xf16, #blocked>
      %89 = ttg.convert_layout %88 : tensor<16x64xf16, #blocked> -> tensor<16x64xf16, #ttg.dot_op<{opIdx = 0, parent = #blocked1}>>
      %90 = ttg.convert_layout %83 : tensor<64x32xf16, #blocked2> -> tensor<64x32xf16, #ttg.dot_op<{opIdx = 1, parent = #blocked1}>>
      %91 = tt.dot %89, %90, %87, inputPrecision = tf32 : tensor<16x64xf16, #ttg.dot_op<{opIdx = 0, parent = #blocked1}>> * tensor<64x32xf16, #ttg.dot_op<{opIdx = 1, parent = #blocked1}>> -> tensor<16x32xf32, #blocked1>
      %92 = arith.mulf %arg6, %68 : tensor<16xf32, #ttg.slice<{dim = 1, parent = #blocked}>>
      %93 = "tt.reduce"(%72) <{axis = 1 : i32}> ({
      ^bb0(%arg8: f32, %arg9: f32):
        %95 = arith.addf %arg8, %arg9 : f32
        tt.reduce.return %95 : f32
      }) : (tensor<16x64xf32, #blocked>) -> tensor<16xf32, #ttg.slice<{dim = 1, parent = #blocked}>>
      %94 = arith.addf %92, %93 : tensor<16xf32, #ttg.slice<{dim = 1, parent = #blocked}>>
      scf.yield %66, %94, %91 : tensor<16xf32, #ttg.slice<{dim = 1, parent = #blocked}>>, tensor<16xf32, #ttg.slice<{dim = 1, parent = #blocked}>>, tensor<16x32xf32, #blocked1>
    }
    %28 = tt.expand_dims %27#1 {axis = 1 : i32} : tensor<16xf32, #ttg.slice<{dim = 1, parent = #blocked}>> -> tensor<16x1xf32, #blocked>
    %29 = ttg.convert_layout %28 : tensor<16x1xf32, #blocked> -> tensor<16x1xf32, #blocked1>
    %30 = tt.broadcast %29 : tensor<16x1xf32, #blocked1> -> tensor<16x32xf32, #blocked1>
    %31 = arith.divf %27#2, %30 : tensor<16x32xf32, #blocked1>
    %32 = tt.splat %arg3 : !tt.ptr<f32> -> tensor<16x1x!tt.ptr<f32>, #blocked4>
    %33 = tt.addptr %32, %14 : tensor<16x1x!tt.ptr<f32>, #blocked4>, tensor<16x1xi32, #blocked4>
    %34 = tt.broadcast %33 : tensor<16x1x!tt.ptr<f32>, #blocked4> -> tensor<16x32x!tt.ptr<f32>, #blocked4>
    %35 = tt.addptr %34, %22 : tensor<16x32x!tt.ptr<f32>, #blocked4>, tensor<16x32xi32, #blocked4>
    %36 = ttg.convert_layout %31 : tensor<16x32xf32, #blocked1> -> tensor<16x32xf32, #blocked4>
    tt.store %35, %36, %25 : tensor<16x32x!tt.ptr<f32>, #blocked4>
    tt.return
  }
}

