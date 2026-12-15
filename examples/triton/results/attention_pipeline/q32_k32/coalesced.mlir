#blocked = #ttg.blocked<{sizePerThread = [2, 2], threadsPerWarp = [2, 16], warpsPerCTA = [4, 1], order = [1, 0]}>
#blocked1 = #ttg.blocked<{sizePerThread = [8, 1], threadsPerWarp = [4, 8], warpsPerCTA = [1, 4], order = [0, 1]}>
#blocked2 = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [8, 4], warpsPerCTA = [4, 1], order = [1, 0]}>
#blocked3 = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [4, 8], warpsPerCTA = [4, 1], order = [1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:89", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @attention(%arg0: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %arg1: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %arg2: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %arg3: !tt.ptr<f32> {tt.divisibility = 16 : i32}) attributes {noinline = false} {
    %cst = arith.constant dense<0xFF800000> : tensor<32xf32, #ttg.slice<{dim = 1, parent = #blocked}>>
    %cst_0 = arith.constant dense<0.000000e+00> : tensor<32xf32, #ttg.slice<{dim = 1, parent = #blocked}>>
    %cst_1 = arith.constant dense<0.000000e+00> : tensor<32x32xf32, #blocked>
    %cst_2 = arith.constant dense<0.255034864> : tensor<32x32xf32, #blocked>
    %cst_3 = arith.constant dense<0xFF800000> : tensor<32x32xf32, #blocked>
    %c0_i32 = arith.constant 0 : i32
    %c128_i32 = arith.constant 128 : i32
    %cst_4 = arith.constant dense<0.000000e+00> : tensor<32x32xf16, #blocked1>
    %cst_5 = arith.constant dense<0.000000e+00> : tensor<32x32xf16, #blocked2>
    %c32_i32 = arith.constant 32 : i32
    %cst_6 = arith.constant dense<32> : tensor<32x1xi32, #blocked2>
    %cst_7 = arith.constant dense<32> : tensor<32x1xi32, #blocked3>
    %cst_8 = arith.constant dense<128> : tensor<32x1xi32, #blocked2>
    %cst_9 = arith.constant dense<128> : tensor<32x1xi32, #blocked3>
    %cst_10 = arith.constant dense<32> : tensor<1x32xi32, #blocked1>
    %cst_11 = arith.constant dense<128> : tensor<1x32xi32, #blocked>
    %cst_12 = arith.constant dense<128> : tensor<1x32xi32, #blocked1>
    %0 = tt.get_program_id x : i32
    %1 = arith.muli %0, %c32_i32 : i32
    %2 = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked2}>>
    %3 = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked3}>>
    %4 = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked2}>>
    %5 = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked3}>>
    %6 = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked}>>
    %7 = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked1}>>
    %8 = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked2}>>
    %9 = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked2}>>
    %10 = tt.splat %1 : i32 -> tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked2}>>
    %11 = tt.splat %1 : i32 -> tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked3}>>
    %12 = tt.splat %1 : i32 -> tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked2}>>
    %13 = tt.splat %1 : i32 -> tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked3}>>
    %14 = arith.addi %10, %2 : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked2}>>
    %15 = arith.addi %11, %3 : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked3}>>
    %16 = arith.addi %12, %4 : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked2}>>
    %17 = arith.addi %13, %5 : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked3}>>
    %18 = tt.expand_dims %14 {axis = 1 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked2}>> -> tensor<32x1xi32, #blocked2>
    %19 = tt.expand_dims %15 {axis = 1 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked3}>> -> tensor<32x1xi32, #blocked3>
    %20 = tt.expand_dims %16 {axis = 1 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked2}>> -> tensor<32x1xi32, #blocked2>
    %21 = tt.expand_dims %17 {axis = 1 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked3}>> -> tensor<32x1xi32, #blocked3>
    %22 = arith.muli %18, %cst_6 : tensor<32x1xi32, #blocked2>
    %23 = arith.muli %19, %cst_7 : tensor<32x1xi32, #blocked3>
    %24 = tt.splat %arg0 : !tt.ptr<f16> -> tensor<32x1x!tt.ptr<f16>, #blocked2>
    %25 = tt.addptr %24, %22 : tensor<32x1x!tt.ptr<f16>, #blocked2>, tensor<32x1xi32, #blocked2>
    %26 = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked2}>>
    %27 = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked3}>>
    %28 = tt.expand_dims %26 {axis = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked2}>> -> tensor<1x32xi32, #blocked2>
    %29 = tt.expand_dims %27 {axis = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked3}>> -> tensor<1x32xi32, #blocked3>
    %30 = tt.broadcast %25 : tensor<32x1x!tt.ptr<f16>, #blocked2> -> tensor<32x32x!tt.ptr<f16>, #blocked2>
    %31 = tt.broadcast %28 : tensor<1x32xi32, #blocked2> -> tensor<32x32xi32, #blocked2>
    %32 = tt.broadcast %29 : tensor<1x32xi32, #blocked3> -> tensor<32x32xi32, #blocked3>
    %33 = tt.addptr %30, %31 : tensor<32x32x!tt.ptr<f16>, #blocked2>, tensor<32x32xi32, #blocked2>
    %34 = arith.cmpi slt, %20, %cst_8 : tensor<32x1xi32, #blocked2>
    %35 = arith.cmpi slt, %21, %cst_9 : tensor<32x1xi32, #blocked3>
    %36 = tt.broadcast %34 : tensor<32x1xi1, #blocked2> -> tensor<32x32xi1, #blocked2>
    %37 = tt.broadcast %35 : tensor<32x1xi1, #blocked3> -> tensor<32x32xi1, #blocked3>
    %38 = tt.load %33, %36, %cst_5 : tensor<32x32x!tt.ptr<f16>, #blocked2>
    %39:3 = scf.for %arg4 = %c0_i32 to %c128_i32 step %c32_i32 iter_args(%arg5 = %cst, %arg6 = %cst_0, %arg7 = %cst_1) -> (tensor<32xf32, #ttg.slice<{dim = 1, parent = #blocked}>>, tensor<32xf32, #ttg.slice<{dim = 1, parent = #blocked}>>, tensor<32x32xf32, #blocked>)  : i32 {
      %48 = tt.splat %arg4 : i32 -> tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked}>>
      %49 = tt.splat %arg4 : i32 -> tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked1}>>
      %50 = tt.splat %arg4 : i32 -> tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked2}>>
      %51 = tt.splat %arg4 : i32 -> tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked2}>>
      %52 = arith.addi %48, %6 : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked}>>
      %53 = arith.addi %49, %7 : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked1}>>
      %54 = arith.addi %50, %8 : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked2}>>
      %55 = arith.addi %51, %9 : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked2}>>
      %56 = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked1}>>
      %57 = tt.expand_dims %56 {axis = 1 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked1}>> -> tensor<32x1xi32, #blocked1>
      %58 = tt.splat %arg1 : !tt.ptr<f16> -> tensor<32x1x!tt.ptr<f16>, #blocked1>
      %59 = tt.addptr %58, %57 : tensor<32x1x!tt.ptr<f16>, #blocked1>, tensor<32x1xi32, #blocked1>
      %60 = tt.expand_dims %52 {axis = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked}>> -> tensor<1x32xi32, #blocked>
      %61 = tt.expand_dims %53 {axis = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked1}>> -> tensor<1x32xi32, #blocked1>
      %62 = arith.muli %61, %cst_10 : tensor<1x32xi32, #blocked1>
      %63 = tt.broadcast %59 : tensor<32x1x!tt.ptr<f16>, #blocked1> -> tensor<32x32x!tt.ptr<f16>, #blocked1>
      %64 = tt.broadcast %62 : tensor<1x32xi32, #blocked1> -> tensor<32x32xi32, #blocked1>
      %65 = tt.addptr %63, %64 : tensor<32x32x!tt.ptr<f16>, #blocked1>, tensor<32x32xi32, #blocked1>
      %66 = arith.cmpi slt, %60, %cst_11 : tensor<1x32xi32, #blocked>
      %67 = arith.cmpi slt, %61, %cst_12 : tensor<1x32xi32, #blocked1>
      %68 = tt.broadcast %66 : tensor<1x32xi1, #blocked> -> tensor<32x32xi1, #blocked>
      %69 = tt.broadcast %67 : tensor<1x32xi1, #blocked1> -> tensor<32x32xi1, #blocked1>
      %70 = tt.load %65, %69, %cst_4 : tensor<32x32x!tt.ptr<f16>, #blocked1>
      %71 = ttg.convert_layout %38 : tensor<32x32xf16, #blocked2> -> tensor<32x32xf16, #ttg.dot_op<{opIdx = 0, parent = #blocked}>>
      %72 = ttg.convert_layout %70 : tensor<32x32xf16, #blocked1> -> tensor<32x32xf16, #ttg.dot_op<{opIdx = 1, parent = #blocked}>>
      %73 = tt.dot %71, %72, %cst_1, inputPrecision = tf32 : tensor<32x32xf16, #ttg.dot_op<{opIdx = 0, parent = #blocked}>> * tensor<32x32xf16, #ttg.dot_op<{opIdx = 1, parent = #blocked}>> -> tensor<32x32xf32, #blocked>
      %74 = arith.mulf %73, %cst_2 : tensor<32x32xf32, #blocked>
      %75 = arith.select %68, %74, %cst_3 : tensor<32x32xi1, #blocked>, tensor<32x32xf32, #blocked>
      %76 = "tt.reduce"(%75) <{axis = 1 : i32}> ({
      ^bb0(%arg8: f32, %arg9: f32):
        %104 = arith.maxnumf %arg8, %arg9 : f32
        tt.reduce.return %104 : f32
      }) : (tensor<32x32xf32, #blocked>) -> tensor<32xf32, #ttg.slice<{dim = 1, parent = #blocked}>>
      %77 = arith.maxnumf %arg5, %76 : tensor<32xf32, #ttg.slice<{dim = 1, parent = #blocked}>>
      %78 = arith.subf %arg5, %77 : tensor<32xf32, #ttg.slice<{dim = 1, parent = #blocked}>>
      %79 = math.exp2 %78 : tensor<32xf32, #ttg.slice<{dim = 1, parent = #blocked}>>
      %80 = tt.expand_dims %77 {axis = 1 : i32} : tensor<32xf32, #ttg.slice<{dim = 1, parent = #blocked}>> -> tensor<32x1xf32, #blocked>
      %81 = tt.broadcast %80 : tensor<32x1xf32, #blocked> -> tensor<32x32xf32, #blocked>
      %82 = arith.subf %75, %81 : tensor<32x32xf32, #blocked>
      %83 = math.exp2 %82 : tensor<32x32xf32, #blocked>
      %84 = tt.expand_dims %54 {axis = 1 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked2}>> -> tensor<32x1xi32, #blocked2>
      %85 = tt.expand_dims %55 {axis = 1 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked2}>> -> tensor<32x1xi32, #blocked2>
      %86 = arith.muli %84, %cst_6 : tensor<32x1xi32, #blocked2>
      %87 = tt.splat %arg2 : !tt.ptr<f16> -> tensor<32x1x!tt.ptr<f16>, #blocked2>
      %88 = tt.addptr %87, %86 : tensor<32x1x!tt.ptr<f16>, #blocked2>, tensor<32x1xi32, #blocked2>
      %89 = tt.broadcast %88 : tensor<32x1x!tt.ptr<f16>, #blocked2> -> tensor<32x32x!tt.ptr<f16>, #blocked2>
      %90 = tt.addptr %89, %31 : tensor<32x32x!tt.ptr<f16>, #blocked2>, tensor<32x32xi32, #blocked2>
      %91 = arith.cmpi slt, %85, %cst_8 : tensor<32x1xi32, #blocked2>
      %92 = tt.broadcast %91 : tensor<32x1xi1, #blocked2> -> tensor<32x32xi1, #blocked2>
      %93 = tt.load %90, %92, %cst_5 : tensor<32x32x!tt.ptr<f16>, #blocked2>
      %94 = tt.expand_dims %79 {axis = 1 : i32} : tensor<32xf32, #ttg.slice<{dim = 1, parent = #blocked}>> -> tensor<32x1xf32, #blocked>
      %95 = tt.broadcast %94 : tensor<32x1xf32, #blocked> -> tensor<32x32xf32, #blocked>
      %96 = arith.mulf %arg7, %95 : tensor<32x32xf32, #blocked>
      %97 = arith.truncf %83 : tensor<32x32xf32, #blocked> to tensor<32x32xf16, #blocked>
      %98 = ttg.convert_layout %97 : tensor<32x32xf16, #blocked> -> tensor<32x32xf16, #ttg.dot_op<{opIdx = 0, parent = #blocked}>>
      %99 = ttg.convert_layout %93 : tensor<32x32xf16, #blocked2> -> tensor<32x32xf16, #ttg.dot_op<{opIdx = 1, parent = #blocked}>>
      %100 = tt.dot %98, %99, %96, inputPrecision = tf32 : tensor<32x32xf16, #ttg.dot_op<{opIdx = 0, parent = #blocked}>> * tensor<32x32xf16, #ttg.dot_op<{opIdx = 1, parent = #blocked}>> -> tensor<32x32xf32, #blocked>
      %101 = arith.mulf %arg6, %79 : tensor<32xf32, #ttg.slice<{dim = 1, parent = #blocked}>>
      %102 = "tt.reduce"(%83) <{axis = 1 : i32}> ({
      ^bb0(%arg8: f32, %arg9: f32):
        %104 = arith.addf %arg8, %arg9 : f32
        tt.reduce.return %104 : f32
      }) : (tensor<32x32xf32, #blocked>) -> tensor<32xf32, #ttg.slice<{dim = 1, parent = #blocked}>>
      %103 = arith.addf %101, %102 : tensor<32xf32, #ttg.slice<{dim = 1, parent = #blocked}>>
      scf.yield %77, %103, %100 : tensor<32xf32, #ttg.slice<{dim = 1, parent = #blocked}>>, tensor<32xf32, #ttg.slice<{dim = 1, parent = #blocked}>>, tensor<32x32xf32, #blocked>
    }
    %40 = tt.expand_dims %39#1 {axis = 1 : i32} : tensor<32xf32, #ttg.slice<{dim = 1, parent = #blocked}>> -> tensor<32x1xf32, #blocked>
    %41 = tt.broadcast %40 : tensor<32x1xf32, #blocked> -> tensor<32x32xf32, #blocked>
    %42 = arith.divf %39#2, %41 : tensor<32x32xf32, #blocked>
    %43 = tt.splat %arg3 : !tt.ptr<f32> -> tensor<32x1x!tt.ptr<f32>, #blocked3>
    %44 = tt.addptr %43, %23 : tensor<32x1x!tt.ptr<f32>, #blocked3>, tensor<32x1xi32, #blocked3>
    %45 = tt.broadcast %44 : tensor<32x1x!tt.ptr<f32>, #blocked3> -> tensor<32x32x!tt.ptr<f32>, #blocked3>
    %46 = tt.addptr %45, %32 : tensor<32x32x!tt.ptr<f32>, #blocked3>, tensor<32x32xi32, #blocked3>
    %47 = ttg.convert_layout %42 : tensor<32x32xf32, #blocked> -> tensor<32x32xf32, #blocked3>
    tt.store %46, %47, %37 : tensor<32x32x!tt.ptr<f32>, #blocked3>
    tt.return
  }
}

