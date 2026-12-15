#blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 32], warpsPerCTA = [4, 1], order = [1, 0]}>
#blocked1 = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
#blocked2 = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [32, 1], warpsPerCTA = [4, 1], order = [1, 0]}>
#blocked3 = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [32, 1], warpsPerCTA = [4, 1], order = [0, 1]}>
#blocked4 = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 32], warpsPerCTA = [1, 4], order = [0, 1]}>
#blocked5 = #ttg.blocked<{sizePerThread = [2, 2], threadsPerWarp = [2, 16], warpsPerCTA = [4, 1], order = [1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:89", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @attention(%arg0: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %arg1: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %arg2: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %arg3: !tt.ptr<f32> {tt.divisibility = 16 : i32}) attributes {noinline = false} {
    %c128_i32 = arith.constant 128 : i32
    %c0_i32 = arith.constant 0 : i32
    %cst = arith.constant dense<0.000000e+00> : tensor<32x32xf16, #blocked>
    %cst_0 = arith.constant dense<0xFF800000> : tensor<32x32xf32, #blocked>
    %cst_1 = arith.constant dense<0.255034864> : tensor<32x32xf32, #blocked>
    %cst_2 = arith.constant dense<128> : tensor<1x32xi32, #blocked>
    %cst_3 = arith.constant dense<32> : tensor<1x32xi32, #blocked>
    %cst_4 = arith.constant dense<0.000000e+00> : tensor<32x32xf32, #blocked>
    %cst_5 = arith.constant dense<0.000000e+00> : tensor<32xf32, #blocked1>
    %cst_6 = arith.constant dense<0xFF800000> : tensor<32xf32, #blocked1>
    %cst_7 = arith.constant dense<128> : tensor<32x1xi32, #blocked2>
    %cst_8 = arith.constant dense<32> : tensor<32x1xi32, #blocked2>
    %c32_i32 = arith.constant 32 : i32
    %0 = tt.get_program_id x : i32
    %1 = arith.muli %0, %c32_i32 : i32
    %2 = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32, #blocked1>
    %3 = tt.splat %1 : i32 -> tensor<32xi32, #blocked1>
    %4 = arith.addi %3, %2 : tensor<32xi32, #blocked1>
    %5 = ttg.convert_layout %4 : tensor<32xi32, #blocked1> -> tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked3}>>
    %6 = tt.expand_dims %5 {axis = 1 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked3}>> -> tensor<32x1xi32, #blocked3>
    %7 = ttg.convert_layout %6 : tensor<32x1xi32, #blocked3> -> tensor<32x1xi32, #blocked2>
    %8 = arith.muli %7, %cst_8 : tensor<32x1xi32, #blocked2>
    %9 = tt.splat %arg0 : !tt.ptr<f16> -> tensor<32x1x!tt.ptr<f16>, #blocked2>
    %10 = tt.addptr %9, %8 : tensor<32x1x!tt.ptr<f16>, #blocked2>, tensor<32x1xi32, #blocked2>
    %11 = ttg.convert_layout %2 : tensor<32xi32, #blocked1> -> tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked4}>>
    %12 = tt.expand_dims %11 {axis = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked4}>> -> tensor<1x32xi32, #blocked4>
    %13 = ttg.convert_layout %12 : tensor<1x32xi32, #blocked4> -> tensor<1x32xi32, #blocked>
    %14 = tt.broadcast %10 : tensor<32x1x!tt.ptr<f16>, #blocked2> -> tensor<32x32x!tt.ptr<f16>, #blocked2>
    %15 = ttg.convert_layout %14 : tensor<32x32x!tt.ptr<f16>, #blocked2> -> tensor<32x32x!tt.ptr<f16>, #blocked>
    %16 = tt.broadcast %13 : tensor<1x32xi32, #blocked> -> tensor<32x32xi32, #blocked>
    %17 = tt.addptr %15, %16 : tensor<32x32x!tt.ptr<f16>, #blocked>, tensor<32x32xi32, #blocked>
    %18 = arith.cmpi slt, %7, %cst_7 : tensor<32x1xi32, #blocked2>
    %19 = tt.broadcast %18 : tensor<32x1xi1, #blocked2> -> tensor<32x32xi1, #blocked2>
    %20 = ttg.convert_layout %19 : tensor<32x32xi1, #blocked2> -> tensor<32x32xi1, #blocked>
    %21 = tt.load %17, %20, %cst : tensor<32x32x!tt.ptr<f16>, #blocked>
    %22:3 = scf.for %arg4 = %c0_i32 to %c128_i32 step %c32_i32 iter_args(%arg5 = %cst_6, %arg6 = %cst_5, %arg7 = %cst_4) -> (tensor<32xf32, #blocked1>, tensor<32xf32, #blocked1>, tensor<32x32xf32, #blocked>)  : i32 {
      %34 = tt.splat %arg4 : i32 -> tensor<32xi32, #blocked1>
      %35 = arith.addi %34, %2 : tensor<32xi32, #blocked1>
      %36 = ttg.convert_layout %2 : tensor<32xi32, #blocked1> -> tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked3}>>
      %37 = tt.expand_dims %36 {axis = 1 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked3}>> -> tensor<32x1xi32, #blocked3>
      %38 = ttg.convert_layout %37 : tensor<32x1xi32, #blocked3> -> tensor<32x1xi32, #blocked2>
      %39 = tt.splat %arg1 : !tt.ptr<f16> -> tensor<32x1x!tt.ptr<f16>, #blocked2>
      %40 = tt.addptr %39, %38 : tensor<32x1x!tt.ptr<f16>, #blocked2>, tensor<32x1xi32, #blocked2>
      %41 = ttg.convert_layout %35 : tensor<32xi32, #blocked1> -> tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked4}>>
      %42 = tt.expand_dims %41 {axis = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked4}>> -> tensor<1x32xi32, #blocked4>
      %43 = ttg.convert_layout %42 : tensor<1x32xi32, #blocked4> -> tensor<1x32xi32, #blocked>
      %44 = arith.muli %43, %cst_3 : tensor<1x32xi32, #blocked>
      %45 = tt.broadcast %40 : tensor<32x1x!tt.ptr<f16>, #blocked2> -> tensor<32x32x!tt.ptr<f16>, #blocked2>
      %46 = ttg.convert_layout %45 : tensor<32x32x!tt.ptr<f16>, #blocked2> -> tensor<32x32x!tt.ptr<f16>, #blocked>
      %47 = tt.broadcast %44 : tensor<1x32xi32, #blocked> -> tensor<32x32xi32, #blocked>
      %48 = tt.addptr %46, %47 : tensor<32x32x!tt.ptr<f16>, #blocked>, tensor<32x32xi32, #blocked>
      %49 = arith.cmpi slt, %43, %cst_2 : tensor<1x32xi32, #blocked>
      %50 = tt.broadcast %49 : tensor<1x32xi1, #blocked> -> tensor<32x32xi1, #blocked>
      %51 = tt.load %48, %50, %cst : tensor<32x32x!tt.ptr<f16>, #blocked>
      %52 = ttg.convert_layout %21 : tensor<32x32xf16, #blocked> -> tensor<32x32xf16, #ttg.dot_op<{opIdx = 0, parent = #blocked5}>>
      %53 = ttg.convert_layout %51 : tensor<32x32xf16, #blocked> -> tensor<32x32xf16, #ttg.dot_op<{opIdx = 1, parent = #blocked5}>>
      %54 = ttg.convert_layout %cst_4 : tensor<32x32xf32, #blocked> -> tensor<32x32xf32, #blocked5>
      %55 = tt.dot %52, %53, %54, inputPrecision = tf32 : tensor<32x32xf16, #ttg.dot_op<{opIdx = 0, parent = #blocked5}>> * tensor<32x32xf16, #ttg.dot_op<{opIdx = 1, parent = #blocked5}>> -> tensor<32x32xf32, #blocked5>
      %56 = ttg.convert_layout %55 : tensor<32x32xf32, #blocked5> -> tensor<32x32xf32, #blocked>
      %57 = arith.mulf %56, %cst_1 : tensor<32x32xf32, #blocked>
      %58 = arith.select %50, %57, %cst_0 : tensor<32x32xi1, #blocked>, tensor<32x32xf32, #blocked>
      %59 = "tt.reduce"(%58) <{axis = 1 : i32}> ({
      ^bb0(%arg8: f32, %arg9: f32):
        %100 = arith.maxnumf %arg8, %arg9 : f32
        tt.reduce.return %100 : f32
      }) : (tensor<32x32xf32, #blocked>) -> tensor<32xf32, #ttg.slice<{dim = 1, parent = #blocked}>>
      %60 = ttg.convert_layout %59 : tensor<32xf32, #ttg.slice<{dim = 1, parent = #blocked}>> -> tensor<32xf32, #blocked1>
      %61 = arith.maxnumf %arg5, %60 : tensor<32xf32, #blocked1>
      %62 = arith.subf %arg5, %61 : tensor<32xf32, #blocked1>
      %63 = math.exp2 %62 : tensor<32xf32, #blocked1>
      %64 = ttg.convert_layout %61 : tensor<32xf32, #blocked1> -> tensor<32xf32, #ttg.slice<{dim = 1, parent = #blocked3}>>
      %65 = tt.expand_dims %64 {axis = 1 : i32} : tensor<32xf32, #ttg.slice<{dim = 1, parent = #blocked3}>> -> tensor<32x1xf32, #blocked3>
      %66 = ttg.convert_layout %65 : tensor<32x1xf32, #blocked3> -> tensor<32x1xf32, #blocked2>
      %67 = tt.broadcast %66 : tensor<32x1xf32, #blocked2> -> tensor<32x32xf32, #blocked2>
      %68 = ttg.convert_layout %67 : tensor<32x32xf32, #blocked2> -> tensor<32x32xf32, #blocked>
      %69 = arith.subf %58, %68 : tensor<32x32xf32, #blocked>
      %70 = math.exp2 %69 : tensor<32x32xf32, #blocked>
      %71 = ttg.convert_layout %35 : tensor<32xi32, #blocked1> -> tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked3}>>
      %72 = tt.expand_dims %71 {axis = 1 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked3}>> -> tensor<32x1xi32, #blocked3>
      %73 = ttg.convert_layout %72 : tensor<32x1xi32, #blocked3> -> tensor<32x1xi32, #blocked2>
      %74 = arith.muli %73, %cst_8 : tensor<32x1xi32, #blocked2>
      %75 = tt.splat %arg2 : !tt.ptr<f16> -> tensor<32x1x!tt.ptr<f16>, #blocked2>
      %76 = tt.addptr %75, %74 : tensor<32x1x!tt.ptr<f16>, #blocked2>, tensor<32x1xi32, #blocked2>
      %77 = tt.broadcast %76 : tensor<32x1x!tt.ptr<f16>, #blocked2> -> tensor<32x32x!tt.ptr<f16>, #blocked2>
      %78 = ttg.convert_layout %77 : tensor<32x32x!tt.ptr<f16>, #blocked2> -> tensor<32x32x!tt.ptr<f16>, #blocked>
      %79 = tt.addptr %78, %16 : tensor<32x32x!tt.ptr<f16>, #blocked>, tensor<32x32xi32, #blocked>
      %80 = arith.cmpi slt, %73, %cst_7 : tensor<32x1xi32, #blocked2>
      %81 = tt.broadcast %80 : tensor<32x1xi1, #blocked2> -> tensor<32x32xi1, #blocked2>
      %82 = ttg.convert_layout %81 : tensor<32x32xi1, #blocked2> -> tensor<32x32xi1, #blocked>
      %83 = tt.load %79, %82, %cst : tensor<32x32x!tt.ptr<f16>, #blocked>
      %84 = ttg.convert_layout %63 : tensor<32xf32, #blocked1> -> tensor<32xf32, #ttg.slice<{dim = 1, parent = #blocked3}>>
      %85 = tt.expand_dims %84 {axis = 1 : i32} : tensor<32xf32, #ttg.slice<{dim = 1, parent = #blocked3}>> -> tensor<32x1xf32, #blocked3>
      %86 = ttg.convert_layout %85 : tensor<32x1xf32, #blocked3> -> tensor<32x1xf32, #blocked2>
      %87 = tt.broadcast %86 : tensor<32x1xf32, #blocked2> -> tensor<32x32xf32, #blocked2>
      %88 = ttg.convert_layout %87 : tensor<32x32xf32, #blocked2> -> tensor<32x32xf32, #blocked>
      %89 = arith.mulf %arg7, %88 : tensor<32x32xf32, #blocked>
      %90 = arith.truncf %70 : tensor<32x32xf32, #blocked> to tensor<32x32xf16, #blocked>
      %91 = ttg.convert_layout %90 : tensor<32x32xf16, #blocked> -> tensor<32x32xf16, #ttg.dot_op<{opIdx = 0, parent = #blocked5}>>
      %92 = ttg.convert_layout %83 : tensor<32x32xf16, #blocked> -> tensor<32x32xf16, #ttg.dot_op<{opIdx = 1, parent = #blocked5}>>
      %93 = ttg.convert_layout %89 : tensor<32x32xf32, #blocked> -> tensor<32x32xf32, #blocked5>
      %94 = tt.dot %91, %92, %93, inputPrecision = tf32 : tensor<32x32xf16, #ttg.dot_op<{opIdx = 0, parent = #blocked5}>> * tensor<32x32xf16, #ttg.dot_op<{opIdx = 1, parent = #blocked5}>> -> tensor<32x32xf32, #blocked5>
      %95 = ttg.convert_layout %94 : tensor<32x32xf32, #blocked5> -> tensor<32x32xf32, #blocked>
      %96 = arith.mulf %arg6, %63 : tensor<32xf32, #blocked1>
      %97 = "tt.reduce"(%70) <{axis = 1 : i32}> ({
      ^bb0(%arg8: f32, %arg9: f32):
        %100 = arith.addf %arg8, %arg9 : f32
        tt.reduce.return %100 : f32
      }) : (tensor<32x32xf32, #blocked>) -> tensor<32xf32, #ttg.slice<{dim = 1, parent = #blocked}>>
      %98 = ttg.convert_layout %97 : tensor<32xf32, #ttg.slice<{dim = 1, parent = #blocked}>> -> tensor<32xf32, #blocked1>
      %99 = arith.addf %96, %98 : tensor<32xf32, #blocked1>
      scf.yield %61, %99, %95 : tensor<32xf32, #blocked1>, tensor<32xf32, #blocked1>, tensor<32x32xf32, #blocked>
    }
    %23 = ttg.convert_layout %22#1 : tensor<32xf32, #blocked1> -> tensor<32xf32, #ttg.slice<{dim = 1, parent = #blocked3}>>
    %24 = tt.expand_dims %23 {axis = 1 : i32} : tensor<32xf32, #ttg.slice<{dim = 1, parent = #blocked3}>> -> tensor<32x1xf32, #blocked3>
    %25 = ttg.convert_layout %24 : tensor<32x1xf32, #blocked3> -> tensor<32x1xf32, #blocked2>
    %26 = tt.broadcast %25 : tensor<32x1xf32, #blocked2> -> tensor<32x32xf32, #blocked2>
    %27 = ttg.convert_layout %26 : tensor<32x32xf32, #blocked2> -> tensor<32x32xf32, #blocked>
    %28 = arith.divf %22#2, %27 : tensor<32x32xf32, #blocked>
    %29 = tt.splat %arg3 : !tt.ptr<f32> -> tensor<32x1x!tt.ptr<f32>, #blocked2>
    %30 = tt.addptr %29, %8 : tensor<32x1x!tt.ptr<f32>, #blocked2>, tensor<32x1xi32, #blocked2>
    %31 = tt.broadcast %30 : tensor<32x1x!tt.ptr<f32>, #blocked2> -> tensor<32x32x!tt.ptr<f32>, #blocked2>
    %32 = ttg.convert_layout %31 : tensor<32x32x!tt.ptr<f32>, #blocked2> -> tensor<32x32x!tt.ptr<f32>, #blocked>
    %33 = tt.addptr %32, %16 : tensor<32x32x!tt.ptr<f32>, #blocked>, tensor<32x32xi32, #blocked>
    tt.store %33, %28, %20 : tensor<32x32x!tt.ptr<f32>, #blocked>
    tt.return
  }
}

