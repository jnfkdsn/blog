module {
  tt.func public @attention(%arg0: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %arg1: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %arg2: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %arg3: !tt.ptr<f32> {tt.divisibility = 16 : i32}) attributes {noinline = false} {
    %c128_i32 = arith.constant 128 : i32
    %c0_i32 = arith.constant 0 : i32
    %cst = arith.constant dense<0.000000e+00> : tensor<32x32xf16>
    %cst_0 = arith.constant dense<0xFF800000> : tensor<32x32xf32>
    %cst_1 = arith.constant dense<0.255034864> : tensor<32x32xf32>
    %cst_2 = arith.constant dense<128> : tensor<1x32xi32>
    %cst_3 = arith.constant dense<32> : tensor<1x32xi32>
    %cst_4 = arith.constant dense<0.000000e+00> : tensor<32x32xf32>
    %cst_5 = arith.constant dense<0.000000e+00> : tensor<32xf32>
    %cst_6 = arith.constant dense<0xFF800000> : tensor<32xf32>
    %cst_7 = arith.constant dense<128> : tensor<32x1xi32>
    %cst_8 = arith.constant dense<32> : tensor<32x1xi32>
    %c32_i32 = arith.constant 32 : i32
    %0 = tt.get_program_id x : i32
    %1 = arith.muli %0, %c32_i32 : i32
    %2 = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32>
    %3 = tt.splat %1 : i32 -> tensor<32xi32>
    %4 = arith.addi %3, %2 : tensor<32xi32>
    %5 = tt.expand_dims %4 {axis = 1 : i32} : tensor<32xi32> -> tensor<32x1xi32>
    %6 = arith.muli %5, %cst_8 : tensor<32x1xi32>
    %7 = tt.splat %arg0 : !tt.ptr<f16> -> tensor<32x1x!tt.ptr<f16>>
    %8 = tt.addptr %7, %6 : tensor<32x1x!tt.ptr<f16>>, tensor<32x1xi32>
    %9 = tt.expand_dims %2 {axis = 0 : i32} : tensor<32xi32> -> tensor<1x32xi32>
    %10 = tt.broadcast %8 : tensor<32x1x!tt.ptr<f16>> -> tensor<32x32x!tt.ptr<f16>>
    %11 = tt.broadcast %9 : tensor<1x32xi32> -> tensor<32x32xi32>
    %12 = tt.addptr %10, %11 : tensor<32x32x!tt.ptr<f16>>, tensor<32x32xi32>
    %13 = arith.cmpi slt, %5, %cst_7 : tensor<32x1xi32>
    %14 = tt.broadcast %13 : tensor<32x1xi1> -> tensor<32x32xi1>
    %15 = tt.load %12, %14, %cst : tensor<32x32x!tt.ptr<f16>>
    %16:3 = scf.for %arg4 = %c0_i32 to %c128_i32 step %c32_i32 iter_args(%arg5 = %cst_6, %arg6 = %cst_5, %arg7 = %cst_4) -> (tensor<32xf32>, tensor<32xf32>, tensor<32x32xf32>)  : i32 {
      %24 = tt.splat %arg4 : i32 -> tensor<32xi32>
      %25 = arith.addi %24, %2 : tensor<32xi32>
      %26 = tt.expand_dims %2 {axis = 1 : i32} : tensor<32xi32> -> tensor<32x1xi32>
      %27 = tt.splat %arg1 : !tt.ptr<f16> -> tensor<32x1x!tt.ptr<f16>>
      %28 = tt.addptr %27, %26 : tensor<32x1x!tt.ptr<f16>>, tensor<32x1xi32>
      %29 = tt.expand_dims %25 {axis = 0 : i32} : tensor<32xi32> -> tensor<1x32xi32>
      %30 = arith.muli %29, %cst_3 : tensor<1x32xi32>
      %31 = tt.broadcast %28 : tensor<32x1x!tt.ptr<f16>> -> tensor<32x32x!tt.ptr<f16>>
      %32 = tt.broadcast %30 : tensor<1x32xi32> -> tensor<32x32xi32>
      %33 = tt.addptr %31, %32 : tensor<32x32x!tt.ptr<f16>>, tensor<32x32xi32>
      %34 = arith.cmpi slt, %29, %cst_2 : tensor<1x32xi32>
      %35 = tt.broadcast %34 : tensor<1x32xi1> -> tensor<32x32xi1>
      %36 = tt.load %33, %35, %cst : tensor<32x32x!tt.ptr<f16>>
      %37 = tt.dot %15, %36, %cst_4, inputPrecision = tf32 : tensor<32x32xf16> * tensor<32x32xf16> -> tensor<32x32xf32>
      %38 = arith.mulf %37, %cst_1 : tensor<32x32xf32>
      %39 = arith.select %35, %38, %cst_0 : tensor<32x32xi1>, tensor<32x32xf32>
      %40 = "tt.reduce"(%39) <{axis = 1 : i32}> ({
      ^bb0(%arg8: f32, %arg9: f32):
        %65 = arith.maxnumf %arg8, %arg9 : f32
        tt.reduce.return %65 : f32
      }) : (tensor<32x32xf32>) -> tensor<32xf32>
      %41 = arith.maxnumf %arg5, %40 : tensor<32xf32>
      %42 = arith.subf %arg5, %41 : tensor<32xf32>
      %43 = math.exp2 %42 : tensor<32xf32>
      %44 = tt.expand_dims %41 {axis = 1 : i32} : tensor<32xf32> -> tensor<32x1xf32>
      %45 = tt.broadcast %44 : tensor<32x1xf32> -> tensor<32x32xf32>
      %46 = arith.subf %39, %45 : tensor<32x32xf32>
      %47 = math.exp2 %46 : tensor<32x32xf32>
      %48 = tt.expand_dims %25 {axis = 1 : i32} : tensor<32xi32> -> tensor<32x1xi32>
      %49 = arith.muli %48, %cst_8 : tensor<32x1xi32>
      %50 = tt.splat %arg2 : !tt.ptr<f16> -> tensor<32x1x!tt.ptr<f16>>
      %51 = tt.addptr %50, %49 : tensor<32x1x!tt.ptr<f16>>, tensor<32x1xi32>
      %52 = tt.broadcast %51 : tensor<32x1x!tt.ptr<f16>> -> tensor<32x32x!tt.ptr<f16>>
      %53 = tt.addptr %52, %11 : tensor<32x32x!tt.ptr<f16>>, tensor<32x32xi32>
      %54 = arith.cmpi slt, %48, %cst_7 : tensor<32x1xi32>
      %55 = tt.broadcast %54 : tensor<32x1xi1> -> tensor<32x32xi1>
      %56 = tt.load %53, %55, %cst : tensor<32x32x!tt.ptr<f16>>
      %57 = tt.expand_dims %43 {axis = 1 : i32} : tensor<32xf32> -> tensor<32x1xf32>
      %58 = tt.broadcast %57 : tensor<32x1xf32> -> tensor<32x32xf32>
      %59 = arith.mulf %arg7, %58 : tensor<32x32xf32>
      %60 = arith.truncf %47 : tensor<32x32xf32> to tensor<32x32xf16>
      %61 = tt.dot %60, %56, %59, inputPrecision = tf32 : tensor<32x32xf16> * tensor<32x32xf16> -> tensor<32x32xf32>
      %62 = arith.mulf %arg6, %43 : tensor<32xf32>
      %63 = "tt.reduce"(%47) <{axis = 1 : i32}> ({
      ^bb0(%arg8: f32, %arg9: f32):
        %65 = arith.addf %arg8, %arg9 : f32
        tt.reduce.return %65 : f32
      }) : (tensor<32x32xf32>) -> tensor<32xf32>
      %64 = arith.addf %62, %63 : tensor<32xf32>
      scf.yield %41, %64, %61 : tensor<32xf32>, tensor<32xf32>, tensor<32x32xf32>
    }
    %17 = tt.expand_dims %16#1 {axis = 1 : i32} : tensor<32xf32> -> tensor<32x1xf32>
    %18 = tt.broadcast %17 : tensor<32x1xf32> -> tensor<32x32xf32>
    %19 = arith.divf %16#2, %18 : tensor<32x32xf32>
    %20 = tt.splat %arg3 : !tt.ptr<f32> -> tensor<32x1x!tt.ptr<f32>>
    %21 = tt.addptr %20, %6 : tensor<32x1x!tt.ptr<f32>>, tensor<32x1xi32>
    %22 = tt.broadcast %21 : tensor<32x1x!tt.ptr<f32>> -> tensor<32x32x!tt.ptr<f32>>
    %23 = tt.addptr %22, %11 : tensor<32x32x!tt.ptr<f32>>, tensor<32x32xi32>
    tt.store %23, %19, %14 : tensor<32x32x!tt.ptr<f32>>
    tt.return
  }
}
