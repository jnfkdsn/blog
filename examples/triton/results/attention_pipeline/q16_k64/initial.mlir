#blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 32], warpsPerCTA = [4, 1], order = [1, 0]}>
#blocked1 = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 32], warpsPerCTA = [2, 2], order = [1, 0]}>
#blocked2 = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [32, 1], warpsPerCTA = [4, 1], order = [1, 0]}>
#blocked3 = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
#blocked4 = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [32, 1], warpsPerCTA = [4, 1], order = [0, 1]}>
#blocked5 = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 32], warpsPerCTA = [1, 4], order = [0, 1]}>
#blocked6 = #ttg.blocked<{sizePerThread = [2, 2], threadsPerWarp = [1, 32], warpsPerCTA = [4, 1], order = [1, 0]}>
#blocked7 = #ttg.blocked<{sizePerThread = [2, 2], threadsPerWarp = [2, 16], warpsPerCTA = [4, 1], order = [1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:89", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @attention(%arg0: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %arg1: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %arg2: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %arg3: !tt.ptr<f32> {tt.divisibility = 16 : i32}) attributes {noinline = false} {
    %cst = arith.constant dense<0.000000e+00> : tensor<64x32xf16, #blocked>
    %cst_0 = arith.constant dense<0.000000e+00> : tensor<32x64xf16, #blocked1>
    %c64_i32 = arith.constant 64 : i32
    %c128_i32 = arith.constant 128 : i32
    %c0_i32 = arith.constant 0 : i32
    %cst_1 = arith.constant dense<0.000000e+00> : tensor<16x32xf16, #blocked>
    %cst_2 = arith.constant dense<128> : tensor<64x1xi32, #blocked2>
    %cst_3 = arith.constant dense<32> : tensor<64x1xi32, #blocked2>
    %cst_4 = arith.constant dense<0xFF800000> : tensor<16x64xf32, #blocked1>
    %cst_5 = arith.constant dense<0.255034864> : tensor<16x64xf32, #blocked1>
    %cst_6 = arith.constant dense<0.000000e+00> : tensor<16x64xf32, #blocked1>
    %cst_7 = arith.constant dense<128> : tensor<1x64xi32, #blocked1>
    %cst_8 = arith.constant dense<32> : tensor<1x64xi32, #blocked1>
    %cst_9 = arith.constant dense<0.000000e+00> : tensor<16x32xf32, #blocked>
    %cst_10 = arith.constant dense<0.000000e+00> : tensor<16xf32, #blocked3>
    %cst_11 = arith.constant dense<0xFF800000> : tensor<16xf32, #blocked3>
    %cst_12 = arith.constant dense<128> : tensor<16x1xi32, #blocked2>
    %cst_13 = arith.constant dense<32> : tensor<16x1xi32, #blocked2>
    %c16_i32 = arith.constant 16 : i32
    %0 = tt.get_program_id x : i32
    %1 = arith.muli %0, %c16_i32 : i32
    %2 = tt.make_range {end = 16 : i32, start = 0 : i32} : tensor<16xi32, #blocked3>
    %3 = tt.splat %1 : i32 -> tensor<16xi32, #blocked3>
    %4 = arith.addi %3, %2 : tensor<16xi32, #blocked3>
    %5 = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #blocked3>
    %6 = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32, #blocked3>
    %7 = ttg.convert_layout %4 : tensor<16xi32, #blocked3> -> tensor<16xi32, #ttg.slice<{dim = 1, parent = #blocked4}>>
    %8 = tt.expand_dims %7 {axis = 1 : i32} : tensor<16xi32, #ttg.slice<{dim = 1, parent = #blocked4}>> -> tensor<16x1xi32, #blocked4>
    %9 = ttg.convert_layout %8 : tensor<16x1xi32, #blocked4> -> tensor<16x1xi32, #blocked2>
    %10 = arith.muli %9, %cst_13 : tensor<16x1xi32, #blocked2>
    %11 = tt.splat %arg0 : !tt.ptr<f16> -> tensor<16x1x!tt.ptr<f16>, #blocked2>
    %12 = tt.addptr %11, %10 : tensor<16x1x!tt.ptr<f16>, #blocked2>, tensor<16x1xi32, #blocked2>
    %13 = ttg.convert_layout %6 : tensor<32xi32, #blocked3> -> tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked5}>>
    %14 = tt.expand_dims %13 {axis = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked5}>> -> tensor<1x32xi32, #blocked5>
    %15 = ttg.convert_layout %14 : tensor<1x32xi32, #blocked5> -> tensor<1x32xi32, #blocked>
    %16 = tt.broadcast %12 : tensor<16x1x!tt.ptr<f16>, #blocked2> -> tensor<16x32x!tt.ptr<f16>, #blocked2>
    %17 = ttg.convert_layout %16 : tensor<16x32x!tt.ptr<f16>, #blocked2> -> tensor<16x32x!tt.ptr<f16>, #blocked>
    %18 = tt.broadcast %15 : tensor<1x32xi32, #blocked> -> tensor<16x32xi32, #blocked>
    %19 = tt.addptr %17, %18 : tensor<16x32x!tt.ptr<f16>, #blocked>, tensor<16x32xi32, #blocked>
    %20 = arith.cmpi slt, %9, %cst_12 : tensor<16x1xi32, #blocked2>
    %21 = tt.broadcast %20 : tensor<16x1xi1, #blocked2> -> tensor<16x32xi1, #blocked2>
    %22 = ttg.convert_layout %21 : tensor<16x32xi1, #blocked2> -> tensor<16x32xi1, #blocked>
    %23 = tt.load %19, %22, %cst_1 : tensor<16x32x!tt.ptr<f16>, #blocked>
    %24:3 = scf.for %arg4 = %c0_i32 to %c128_i32 step %c64_i32 iter_args(%arg5 = %cst_11, %arg6 = %cst_10, %arg7 = %cst_9) -> (tensor<16xf32, #blocked3>, tensor<16xf32, #blocked3>, tensor<16x32xf32, #blocked>)  : i32 {
      %36 = tt.splat %arg4 : i32 -> tensor<64xi32, #blocked3>
      %37 = arith.addi %36, %5 : tensor<64xi32, #blocked3>
      %38 = ttg.convert_layout %6 : tensor<32xi32, #blocked3> -> tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked4}>>
      %39 = tt.expand_dims %38 {axis = 1 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked4}>> -> tensor<32x1xi32, #blocked4>
      %40 = ttg.convert_layout %39 : tensor<32x1xi32, #blocked4> -> tensor<32x1xi32, #blocked2>
      %41 = tt.splat %arg1 : !tt.ptr<f16> -> tensor<32x1x!tt.ptr<f16>, #blocked2>
      %42 = tt.addptr %41, %40 : tensor<32x1x!tt.ptr<f16>, #blocked2>, tensor<32x1xi32, #blocked2>
      %43 = ttg.convert_layout %37 : tensor<64xi32, #blocked3> -> tensor<64xi32, #ttg.slice<{dim = 0, parent = #blocked5}>>
      %44 = tt.expand_dims %43 {axis = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 0, parent = #blocked5}>> -> tensor<1x64xi32, #blocked5>
      %45 = ttg.convert_layout %44 : tensor<1x64xi32, #blocked5> -> tensor<1x64xi32, #blocked1>
      %46 = arith.muli %45, %cst_8 : tensor<1x64xi32, #blocked1>
      %47 = tt.broadcast %42 : tensor<32x1x!tt.ptr<f16>, #blocked2> -> tensor<32x64x!tt.ptr<f16>, #blocked2>
      %48 = ttg.convert_layout %47 : tensor<32x64x!tt.ptr<f16>, #blocked2> -> tensor<32x64x!tt.ptr<f16>, #blocked1>
      %49 = tt.broadcast %46 : tensor<1x64xi32, #blocked1> -> tensor<32x64xi32, #blocked1>
      %50 = tt.addptr %48, %49 : tensor<32x64x!tt.ptr<f16>, #blocked1>, tensor<32x64xi32, #blocked1>
      %51 = arith.cmpi slt, %45, %cst_7 : tensor<1x64xi32, #blocked1>
      %52 = tt.broadcast %51 : tensor<1x64xi1, #blocked1> -> tensor<32x64xi1, #blocked1>
      %53 = tt.load %50, %52, %cst_0 : tensor<32x64x!tt.ptr<f16>, #blocked1>
      %54 = ttg.convert_layout %23 : tensor<16x32xf16, #blocked> -> tensor<16x32xf16, #ttg.dot_op<{opIdx = 0, parent = #blocked6}>>
      %55 = ttg.convert_layout %53 : tensor<32x64xf16, #blocked1> -> tensor<32x64xf16, #ttg.dot_op<{opIdx = 1, parent = #blocked6}>>
      %56 = ttg.convert_layout %cst_6 : tensor<16x64xf32, #blocked1> -> tensor<16x64xf32, #blocked6>
      %57 = tt.dot %54, %55, %56, inputPrecision = tf32 : tensor<16x32xf16, #ttg.dot_op<{opIdx = 0, parent = #blocked6}>> * tensor<32x64xf16, #ttg.dot_op<{opIdx = 1, parent = #blocked6}>> -> tensor<16x64xf32, #blocked6>
      %58 = ttg.convert_layout %57 : tensor<16x64xf32, #blocked6> -> tensor<16x64xf32, #blocked1>
      %59 = arith.mulf %58, %cst_5 : tensor<16x64xf32, #blocked1>
      %60 = tt.broadcast %51 : tensor<1x64xi1, #blocked1> -> tensor<16x64xi1, #blocked1>
      %61 = arith.select %60, %59, %cst_4 : tensor<16x64xi1, #blocked1>, tensor<16x64xf32, #blocked1>
      %62 = "tt.reduce"(%61) <{axis = 1 : i32}> ({
      ^bb0(%arg8: f32, %arg9: f32):
        %104 = arith.maxnumf %arg8, %arg9 : f32
        tt.reduce.return %104 : f32
      }) : (tensor<16x64xf32, #blocked1>) -> tensor<16xf32, #ttg.slice<{dim = 1, parent = #blocked1}>>
      %63 = ttg.convert_layout %62 : tensor<16xf32, #ttg.slice<{dim = 1, parent = #blocked1}>> -> tensor<16xf32, #blocked3>
      %64 = arith.maxnumf %arg5, %63 : tensor<16xf32, #blocked3>
      %65 = arith.subf %arg5, %64 : tensor<16xf32, #blocked3>
      %66 = math.exp2 %65 : tensor<16xf32, #blocked3>
      %67 = ttg.convert_layout %64 : tensor<16xf32, #blocked3> -> tensor<16xf32, #ttg.slice<{dim = 1, parent = #blocked4}>>
      %68 = tt.expand_dims %67 {axis = 1 : i32} : tensor<16xf32, #ttg.slice<{dim = 1, parent = #blocked4}>> -> tensor<16x1xf32, #blocked4>
      %69 = ttg.convert_layout %68 : tensor<16x1xf32, #blocked4> -> tensor<16x1xf32, #blocked2>
      %70 = tt.broadcast %69 : tensor<16x1xf32, #blocked2> -> tensor<16x64xf32, #blocked2>
      %71 = ttg.convert_layout %70 : tensor<16x64xf32, #blocked2> -> tensor<16x64xf32, #blocked1>
      %72 = arith.subf %61, %71 : tensor<16x64xf32, #blocked1>
      %73 = math.exp2 %72 : tensor<16x64xf32, #blocked1>
      %74 = ttg.convert_layout %37 : tensor<64xi32, #blocked3> -> tensor<64xi32, #ttg.slice<{dim = 1, parent = #blocked4}>>
      %75 = tt.expand_dims %74 {axis = 1 : i32} : tensor<64xi32, #ttg.slice<{dim = 1, parent = #blocked4}>> -> tensor<64x1xi32, #blocked4>
      %76 = ttg.convert_layout %75 : tensor<64x1xi32, #blocked4> -> tensor<64x1xi32, #blocked2>
      %77 = arith.muli %76, %cst_3 : tensor<64x1xi32, #blocked2>
      %78 = tt.splat %arg2 : !tt.ptr<f16> -> tensor<64x1x!tt.ptr<f16>, #blocked2>
      %79 = tt.addptr %78, %77 : tensor<64x1x!tt.ptr<f16>, #blocked2>, tensor<64x1xi32, #blocked2>
      %80 = tt.broadcast %79 : tensor<64x1x!tt.ptr<f16>, #blocked2> -> tensor<64x32x!tt.ptr<f16>, #blocked2>
      %81 = ttg.convert_layout %80 : tensor<64x32x!tt.ptr<f16>, #blocked2> -> tensor<64x32x!tt.ptr<f16>, #blocked>
      %82 = tt.broadcast %15 : tensor<1x32xi32, #blocked> -> tensor<64x32xi32, #blocked>
      %83 = tt.addptr %81, %82 : tensor<64x32x!tt.ptr<f16>, #blocked>, tensor<64x32xi32, #blocked>
      %84 = arith.cmpi slt, %76, %cst_2 : tensor<64x1xi32, #blocked2>
      %85 = tt.broadcast %84 : tensor<64x1xi1, #blocked2> -> tensor<64x32xi1, #blocked2>
      %86 = ttg.convert_layout %85 : tensor<64x32xi1, #blocked2> -> tensor<64x32xi1, #blocked>
      %87 = tt.load %83, %86, %cst : tensor<64x32x!tt.ptr<f16>, #blocked>
      %88 = ttg.convert_layout %66 : tensor<16xf32, #blocked3> -> tensor<16xf32, #ttg.slice<{dim = 1, parent = #blocked4}>>
      %89 = tt.expand_dims %88 {axis = 1 : i32} : tensor<16xf32, #ttg.slice<{dim = 1, parent = #blocked4}>> -> tensor<16x1xf32, #blocked4>
      %90 = ttg.convert_layout %89 : tensor<16x1xf32, #blocked4> -> tensor<16x1xf32, #blocked2>
      %91 = tt.broadcast %90 : tensor<16x1xf32, #blocked2> -> tensor<16x32xf32, #blocked2>
      %92 = ttg.convert_layout %91 : tensor<16x32xf32, #blocked2> -> tensor<16x32xf32, #blocked>
      %93 = arith.mulf %arg7, %92 : tensor<16x32xf32, #blocked>
      %94 = arith.truncf %73 : tensor<16x64xf32, #blocked1> to tensor<16x64xf16, #blocked1>
      %95 = ttg.convert_layout %94 : tensor<16x64xf16, #blocked1> -> tensor<16x64xf16, #ttg.dot_op<{opIdx = 0, parent = #blocked7}>>
      %96 = ttg.convert_layout %87 : tensor<64x32xf16, #blocked> -> tensor<64x32xf16, #ttg.dot_op<{opIdx = 1, parent = #blocked7}>>
      %97 = ttg.convert_layout %93 : tensor<16x32xf32, #blocked> -> tensor<16x32xf32, #blocked7>
      %98 = tt.dot %95, %96, %97, inputPrecision = tf32 : tensor<16x64xf16, #ttg.dot_op<{opIdx = 0, parent = #blocked7}>> * tensor<64x32xf16, #ttg.dot_op<{opIdx = 1, parent = #blocked7}>> -> tensor<16x32xf32, #blocked7>
      %99 = ttg.convert_layout %98 : tensor<16x32xf32, #blocked7> -> tensor<16x32xf32, #blocked>
      %100 = arith.mulf %arg6, %66 : tensor<16xf32, #blocked3>
      %101 = "tt.reduce"(%73) <{axis = 1 : i32}> ({
      ^bb0(%arg8: f32, %arg9: f32):
        %104 = arith.addf %arg8, %arg9 : f32
        tt.reduce.return %104 : f32
      }) : (tensor<16x64xf32, #blocked1>) -> tensor<16xf32, #ttg.slice<{dim = 1, parent = #blocked1}>>
      %102 = ttg.convert_layout %101 : tensor<16xf32, #ttg.slice<{dim = 1, parent = #blocked1}>> -> tensor<16xf32, #blocked3>
      %103 = arith.addf %100, %102 : tensor<16xf32, #blocked3>
      scf.yield %64, %103, %99 : tensor<16xf32, #blocked3>, tensor<16xf32, #blocked3>, tensor<16x32xf32, #blocked>
    }
    %25 = ttg.convert_layout %24#1 : tensor<16xf32, #blocked3> -> tensor<16xf32, #ttg.slice<{dim = 1, parent = #blocked4}>>
    %26 = tt.expand_dims %25 {axis = 1 : i32} : tensor<16xf32, #ttg.slice<{dim = 1, parent = #blocked4}>> -> tensor<16x1xf32, #blocked4>
    %27 = ttg.convert_layout %26 : tensor<16x1xf32, #blocked4> -> tensor<16x1xf32, #blocked2>
    %28 = tt.broadcast %27 : tensor<16x1xf32, #blocked2> -> tensor<16x32xf32, #blocked2>
    %29 = ttg.convert_layout %28 : tensor<16x32xf32, #blocked2> -> tensor<16x32xf32, #blocked>
    %30 = arith.divf %24#2, %29 : tensor<16x32xf32, #blocked>
    %31 = tt.splat %arg3 : !tt.ptr<f32> -> tensor<16x1x!tt.ptr<f32>, #blocked2>
    %32 = tt.addptr %31, %10 : tensor<16x1x!tt.ptr<f32>, #blocked2>, tensor<16x1xi32, #blocked2>
    %33 = tt.broadcast %32 : tensor<16x1x!tt.ptr<f32>, #blocked2> -> tensor<16x32x!tt.ptr<f32>, #blocked2>
    %34 = ttg.convert_layout %33 : tensor<16x32x!tt.ptr<f32>, #blocked2> -> tensor<16x32x!tt.ptr<f32>, #blocked>
    %35 = tt.addptr %34, %18 : tensor<16x32x!tt.ptr<f32>, #blocked>, tensor<16x32xi32, #blocked>
    tt.store %35, %30, %22 : tensor<16x32x!tt.ptr<f32>, #blocked>
    tt.return
  }
}

