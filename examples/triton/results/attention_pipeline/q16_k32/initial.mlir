#blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 32], warpsPerCTA = [4, 1], order = [1, 0]}>
#blocked1 = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [32, 1], warpsPerCTA = [4, 1], order = [1, 0]}>
#blocked2 = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
#blocked3 = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [32, 1], warpsPerCTA = [4, 1], order = [0, 1]}>
#blocked4 = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 32], warpsPerCTA = [1, 4], order = [0, 1]}>
#blocked5 = #ttg.blocked<{sizePerThread = [2, 2], threadsPerWarp = [2, 16], warpsPerCTA = [4, 1], order = [1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:89", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @attention(%arg0: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %arg1: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %arg2: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %arg3: !tt.ptr<f32> {tt.divisibility = 16 : i32}) attributes {noinline = false} {
    %cst = arith.constant dense<0.000000e+00> : tensor<32x32xf16, #blocked>
    %c32_i32 = arith.constant 32 : i32
    %c128_i32 = arith.constant 128 : i32
    %c0_i32 = arith.constant 0 : i32
    %cst_0 = arith.constant dense<0.000000e+00> : tensor<16x32xf16, #blocked>
    %cst_1 = arith.constant dense<128> : tensor<32x1xi32, #blocked1>
    %cst_2 = arith.constant dense<32> : tensor<32x1xi32, #blocked1>
    %cst_3 = arith.constant dense<0xFF800000> : tensor<16x32xf32, #blocked>
    %cst_4 = arith.constant dense<0.255034864> : tensor<16x32xf32, #blocked>
    %cst_5 = arith.constant dense<128> : tensor<1x32xi32, #blocked>
    %cst_6 = arith.constant dense<32> : tensor<1x32xi32, #blocked>
    %cst_7 = arith.constant dense<0.000000e+00> : tensor<16x32xf32, #blocked>
    %cst_8 = arith.constant dense<0.000000e+00> : tensor<16xf32, #blocked2>
    %cst_9 = arith.constant dense<0xFF800000> : tensor<16xf32, #blocked2>
    %cst_10 = arith.constant dense<128> : tensor<16x1xi32, #blocked1>
    %cst_11 = arith.constant dense<32> : tensor<16x1xi32, #blocked1>
    %c16_i32 = arith.constant 16 : i32
    %0 = tt.get_program_id x : i32
    %1 = arith.muli %0, %c16_i32 : i32
    %2 = tt.make_range {end = 16 : i32, start = 0 : i32} : tensor<16xi32, #blocked2>
    %3 = tt.splat %1 : i32 -> tensor<16xi32, #blocked2>
    %4 = arith.addi %3, %2 : tensor<16xi32, #blocked2>
    %5 = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32, #blocked2>
    %6 = ttg.convert_layout %4 : tensor<16xi32, #blocked2> -> tensor<16xi32, #ttg.slice<{dim = 1, parent = #blocked3}>>
    %7 = tt.expand_dims %6 {axis = 1 : i32} : tensor<16xi32, #ttg.slice<{dim = 1, parent = #blocked3}>> -> tensor<16x1xi32, #blocked3>
    %8 = ttg.convert_layout %7 : tensor<16x1xi32, #blocked3> -> tensor<16x1xi32, #blocked1>
    %9 = arith.muli %8, %cst_11 : tensor<16x1xi32, #blocked1>
    %10 = tt.splat %arg0 : !tt.ptr<f16> -> tensor<16x1x!tt.ptr<f16>, #blocked1>
    %11 = tt.addptr %10, %9 : tensor<16x1x!tt.ptr<f16>, #blocked1>, tensor<16x1xi32, #blocked1>
    %12 = ttg.convert_layout %5 : tensor<32xi32, #blocked2> -> tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked4}>>
    %13 = tt.expand_dims %12 {axis = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked4}>> -> tensor<1x32xi32, #blocked4>
    %14 = ttg.convert_layout %13 : tensor<1x32xi32, #blocked4> -> tensor<1x32xi32, #blocked>
    %15 = tt.broadcast %11 : tensor<16x1x!tt.ptr<f16>, #blocked1> -> tensor<16x32x!tt.ptr<f16>, #blocked1>
    %16 = ttg.convert_layout %15 : tensor<16x32x!tt.ptr<f16>, #blocked1> -> tensor<16x32x!tt.ptr<f16>, #blocked>
    %17 = tt.broadcast %14 : tensor<1x32xi32, #blocked> -> tensor<16x32xi32, #blocked>
    %18 = tt.addptr %16, %17 : tensor<16x32x!tt.ptr<f16>, #blocked>, tensor<16x32xi32, #blocked>
    %19 = arith.cmpi slt, %8, %cst_10 : tensor<16x1xi32, #blocked1>
    %20 = tt.broadcast %19 : tensor<16x1xi1, #blocked1> -> tensor<16x32xi1, #blocked1>
    %21 = ttg.convert_layout %20 : tensor<16x32xi1, #blocked1> -> tensor<16x32xi1, #blocked>
    %22 = tt.load %18, %21, %cst_0 : tensor<16x32x!tt.ptr<f16>, #blocked>
    %23:3 = scf.for %arg4 = %c0_i32 to %c128_i32 step %c32_i32 iter_args(%arg5 = %cst_9, %arg6 = %cst_8, %arg7 = %cst_7) -> (tensor<16xf32, #blocked2>, tensor<16xf32, #blocked2>, tensor<16x32xf32, #blocked>)  : i32 {
      %35 = tt.splat %arg4 : i32 -> tensor<32xi32, #blocked2>
      %36 = arith.addi %35, %5 : tensor<32xi32, #blocked2>
      %37 = ttg.convert_layout %5 : tensor<32xi32, #blocked2> -> tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked3}>>
      %38 = tt.expand_dims %37 {axis = 1 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked3}>> -> tensor<32x1xi32, #blocked3>
      %39 = ttg.convert_layout %38 : tensor<32x1xi32, #blocked3> -> tensor<32x1xi32, #blocked1>
      %40 = tt.splat %arg1 : !tt.ptr<f16> -> tensor<32x1x!tt.ptr<f16>, #blocked1>
      %41 = tt.addptr %40, %39 : tensor<32x1x!tt.ptr<f16>, #blocked1>, tensor<32x1xi32, #blocked1>
      %42 = ttg.convert_layout %36 : tensor<32xi32, #blocked2> -> tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked4}>>
      %43 = tt.expand_dims %42 {axis = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked4}>> -> tensor<1x32xi32, #blocked4>
      %44 = ttg.convert_layout %43 : tensor<1x32xi32, #blocked4> -> tensor<1x32xi32, #blocked>
      %45 = arith.muli %44, %cst_6 : tensor<1x32xi32, #blocked>
      %46 = tt.broadcast %41 : tensor<32x1x!tt.ptr<f16>, #blocked1> -> tensor<32x32x!tt.ptr<f16>, #blocked1>
      %47 = ttg.convert_layout %46 : tensor<32x32x!tt.ptr<f16>, #blocked1> -> tensor<32x32x!tt.ptr<f16>, #blocked>
      %48 = tt.broadcast %45 : tensor<1x32xi32, #blocked> -> tensor<32x32xi32, #blocked>
      %49 = tt.addptr %47, %48 : tensor<32x32x!tt.ptr<f16>, #blocked>, tensor<32x32xi32, #blocked>
      %50 = arith.cmpi slt, %44, %cst_5 : tensor<1x32xi32, #blocked>
      %51 = tt.broadcast %50 : tensor<1x32xi1, #blocked> -> tensor<32x32xi1, #blocked>
      %52 = tt.load %49, %51, %cst : tensor<32x32x!tt.ptr<f16>, #blocked>
      %53 = ttg.convert_layout %22 : tensor<16x32xf16, #blocked> -> tensor<16x32xf16, #ttg.dot_op<{opIdx = 0, parent = #blocked5}>>
      %54 = ttg.convert_layout %52 : tensor<32x32xf16, #blocked> -> tensor<32x32xf16, #ttg.dot_op<{opIdx = 1, parent = #blocked5}>>
      %55 = ttg.convert_layout %cst_7 : tensor<16x32xf32, #blocked> -> tensor<16x32xf32, #blocked5>
      %56 = tt.dot %53, %54, %55, inputPrecision = tf32 : tensor<16x32xf16, #ttg.dot_op<{opIdx = 0, parent = #blocked5}>> * tensor<32x32xf16, #ttg.dot_op<{opIdx = 1, parent = #blocked5}>> -> tensor<16x32xf32, #blocked5>
      %57 = ttg.convert_layout %56 : tensor<16x32xf32, #blocked5> -> tensor<16x32xf32, #blocked>
      %58 = arith.mulf %57, %cst_4 : tensor<16x32xf32, #blocked>
      %59 = tt.broadcast %50 : tensor<1x32xi1, #blocked> -> tensor<16x32xi1, #blocked>
      %60 = arith.select %59, %58, %cst_3 : tensor<16x32xi1, #blocked>, tensor<16x32xf32, #blocked>
      %61 = "tt.reduce"(%60) <{axis = 1 : i32}> ({
      ^bb0(%arg8: f32, %arg9: f32):
        %103 = arith.maxnumf %arg8, %arg9 : f32
        tt.reduce.return %103 : f32
      }) : (tensor<16x32xf32, #blocked>) -> tensor<16xf32, #ttg.slice<{dim = 1, parent = #blocked}>>
      %62 = ttg.convert_layout %61 : tensor<16xf32, #ttg.slice<{dim = 1, parent = #blocked}>> -> tensor<16xf32, #blocked2>
      %63 = arith.maxnumf %arg5, %62 : tensor<16xf32, #blocked2>
      %64 = arith.subf %arg5, %63 : tensor<16xf32, #blocked2>
      %65 = math.exp2 %64 : tensor<16xf32, #blocked2>
      %66 = ttg.convert_layout %63 : tensor<16xf32, #blocked2> -> tensor<16xf32, #ttg.slice<{dim = 1, parent = #blocked3}>>
      %67 = tt.expand_dims %66 {axis = 1 : i32} : tensor<16xf32, #ttg.slice<{dim = 1, parent = #blocked3}>> -> tensor<16x1xf32, #blocked3>
      %68 = ttg.convert_layout %67 : tensor<16x1xf32, #blocked3> -> tensor<16x1xf32, #blocked1>
      %69 = tt.broadcast %68 : tensor<16x1xf32, #blocked1> -> tensor<16x32xf32, #blocked1>
      %70 = ttg.convert_layout %69 : tensor<16x32xf32, #blocked1> -> tensor<16x32xf32, #blocked>
      %71 = arith.subf %60, %70 : tensor<16x32xf32, #blocked>
      %72 = math.exp2 %71 : tensor<16x32xf32, #blocked>
      %73 = ttg.convert_layout %36 : tensor<32xi32, #blocked2> -> tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked3}>>
      %74 = tt.expand_dims %73 {axis = 1 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked3}>> -> tensor<32x1xi32, #blocked3>
      %75 = ttg.convert_layout %74 : tensor<32x1xi32, #blocked3> -> tensor<32x1xi32, #blocked1>
      %76 = arith.muli %75, %cst_2 : tensor<32x1xi32, #blocked1>
      %77 = tt.splat %arg2 : !tt.ptr<f16> -> tensor<32x1x!tt.ptr<f16>, #blocked1>
      %78 = tt.addptr %77, %76 : tensor<32x1x!tt.ptr<f16>, #blocked1>, tensor<32x1xi32, #blocked1>
      %79 = tt.broadcast %78 : tensor<32x1x!tt.ptr<f16>, #blocked1> -> tensor<32x32x!tt.ptr<f16>, #blocked1>
      %80 = ttg.convert_layout %79 : tensor<32x32x!tt.ptr<f16>, #blocked1> -> tensor<32x32x!tt.ptr<f16>, #blocked>
      %81 = tt.broadcast %14 : tensor<1x32xi32, #blocked> -> tensor<32x32xi32, #blocked>
      %82 = tt.addptr %80, %81 : tensor<32x32x!tt.ptr<f16>, #blocked>, tensor<32x32xi32, #blocked>
      %83 = arith.cmpi slt, %75, %cst_1 : tensor<32x1xi32, #blocked1>
      %84 = tt.broadcast %83 : tensor<32x1xi1, #blocked1> -> tensor<32x32xi1, #blocked1>
      %85 = ttg.convert_layout %84 : tensor<32x32xi1, #blocked1> -> tensor<32x32xi1, #blocked>
      %86 = tt.load %82, %85, %cst : tensor<32x32x!tt.ptr<f16>, #blocked>
      %87 = ttg.convert_layout %65 : tensor<16xf32, #blocked2> -> tensor<16xf32, #ttg.slice<{dim = 1, parent = #blocked3}>>
      %88 = tt.expand_dims %87 {axis = 1 : i32} : tensor<16xf32, #ttg.slice<{dim = 1, parent = #blocked3}>> -> tensor<16x1xf32, #blocked3>
      %89 = ttg.convert_layout %88 : tensor<16x1xf32, #blocked3> -> tensor<16x1xf32, #blocked1>
      %90 = tt.broadcast %89 : tensor<16x1xf32, #blocked1> -> tensor<16x32xf32, #blocked1>
      %91 = ttg.convert_layout %90 : tensor<16x32xf32, #blocked1> -> tensor<16x32xf32, #blocked>
      %92 = arith.mulf %arg7, %91 : tensor<16x32xf32, #blocked>
      %93 = arith.truncf %72 : tensor<16x32xf32, #blocked> to tensor<16x32xf16, #blocked>
      %94 = ttg.convert_layout %93 : tensor<16x32xf16, #blocked> -> tensor<16x32xf16, #ttg.dot_op<{opIdx = 0, parent = #blocked5}>>
      %95 = ttg.convert_layout %86 : tensor<32x32xf16, #blocked> -> tensor<32x32xf16, #ttg.dot_op<{opIdx = 1, parent = #blocked5}>>
      %96 = ttg.convert_layout %92 : tensor<16x32xf32, #blocked> -> tensor<16x32xf32, #blocked5>
      %97 = tt.dot %94, %95, %96, inputPrecision = tf32 : tensor<16x32xf16, #ttg.dot_op<{opIdx = 0, parent = #blocked5}>> * tensor<32x32xf16, #ttg.dot_op<{opIdx = 1, parent = #blocked5}>> -> tensor<16x32xf32, #blocked5>
      %98 = ttg.convert_layout %97 : tensor<16x32xf32, #blocked5> -> tensor<16x32xf32, #blocked>
      %99 = arith.mulf %arg6, %65 : tensor<16xf32, #blocked2>
      %100 = "tt.reduce"(%72) <{axis = 1 : i32}> ({
      ^bb0(%arg8: f32, %arg9: f32):
        %103 = arith.addf %arg8, %arg9 : f32
        tt.reduce.return %103 : f32
      }) : (tensor<16x32xf32, #blocked>) -> tensor<16xf32, #ttg.slice<{dim = 1, parent = #blocked}>>
      %101 = ttg.convert_layout %100 : tensor<16xf32, #ttg.slice<{dim = 1, parent = #blocked}>> -> tensor<16xf32, #blocked2>
      %102 = arith.addf %99, %101 : tensor<16xf32, #blocked2>
      scf.yield %63, %102, %98 : tensor<16xf32, #blocked2>, tensor<16xf32, #blocked2>, tensor<16x32xf32, #blocked>
    }
    %24 = ttg.convert_layout %23#1 : tensor<16xf32, #blocked2> -> tensor<16xf32, #ttg.slice<{dim = 1, parent = #blocked3}>>
    %25 = tt.expand_dims %24 {axis = 1 : i32} : tensor<16xf32, #ttg.slice<{dim = 1, parent = #blocked3}>> -> tensor<16x1xf32, #blocked3>
    %26 = ttg.convert_layout %25 : tensor<16x1xf32, #blocked3> -> tensor<16x1xf32, #blocked1>
    %27 = tt.broadcast %26 : tensor<16x1xf32, #blocked1> -> tensor<16x32xf32, #blocked1>
    %28 = ttg.convert_layout %27 : tensor<16x32xf32, #blocked1> -> tensor<16x32xf32, #blocked>
    %29 = arith.divf %23#2, %28 : tensor<16x32xf32, #blocked>
    %30 = tt.splat %arg3 : !tt.ptr<f32> -> tensor<16x1x!tt.ptr<f32>, #blocked1>
    %31 = tt.addptr %30, %9 : tensor<16x1x!tt.ptr<f32>, #blocked1>, tensor<16x1xi32, #blocked1>
    %32 = tt.broadcast %31 : tensor<16x1x!tt.ptr<f32>, #blocked1> -> tensor<16x32x!tt.ptr<f32>, #blocked1>
    %33 = ttg.convert_layout %32 : tensor<16x32x!tt.ptr<f32>, #blocked1> -> tensor<16x32x!tt.ptr<f32>, #blocked>
    %34 = tt.addptr %33, %17 : tensor<16x32x!tt.ptr<f32>, #blocked>, tensor<16x32xi32, #blocked>
    tt.store %34, %29, %21 : tensor<16x32x!tt.ptr<f32>, #blocked>
    tt.return
  }
}

