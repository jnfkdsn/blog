module {
  tt.func public @attention(%arg0: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %arg1: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %arg2: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %arg3: !tt.ptr<f32> {tt.divisibility = 16 : i32}) attributes {noinline = false} {
    %cst = arith.constant dense<0.000000e+00> : tensor<32x64xf16>
    %cst_0 = arith.constant dense<0.000000e+00> : tensor<64x32xf16>
    %c32_i32 = arith.constant 32 : i32
    %c1024_i32 = arith.constant 1024 : i32
    %c0_i32 = arith.constant 0 : i32
    %cst_1 = arith.constant dense<0.000000e+00> : tensor<16x64xf16>
    %cst_2 = arith.constant dense<1024> : tensor<32x1xi32>
    %cst_3 = arith.constant dense<64> : tensor<32x1xi32>
    %cst_4 = arith.constant dense<0xFF800000> : tensor<16x32xf32>
    %cst_5 = arith.constant dense<0.180336878> : tensor<16x32xf32>
    %cst_6 = arith.constant dense<0.000000e+00> : tensor<16x32xf32>
    %cst_7 = arith.constant dense<1024> : tensor<1x32xi32>
    %cst_8 = arith.constant dense<64> : tensor<1x32xi32>
    %cst_9 = arith.constant dense<0.000000e+00> : tensor<16x64xf32>
    %cst_10 = arith.constant dense<0.000000e+00> : tensor<16xf32>
    %cst_11 = arith.constant dense<0xFF800000> : tensor<16xf32>
    %cst_12 = arith.constant dense<1024> : tensor<16x1xi32>
    %cst_13 = arith.constant dense<64> : tensor<16x1xi32>
    %c16_i32 = arith.constant 16 : i32
    %0 = tt.get_program_id x : i32
    %1 = arith.muli %0, %c16_i32 : i32
    %2 = tt.make_range {end = 16 : i32, start = 0 : i32} : tensor<16xi32>
    %3 = tt.splat %1 : i32 -> tensor<16xi32>
    %4 = arith.addi %3, %2 : tensor<16xi32>
    %5 = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32>
    %6 = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32>
    %7 = tt.expand_dims %4 {axis = 1 : i32} : tensor<16xi32> -> tensor<16x1xi32>
    %8 = arith.muli %7, %cst_13 : tensor<16x1xi32>
    %9 = tt.splat %arg0 : !tt.ptr<f16> -> tensor<16x1x!tt.ptr<f16>>
    %10 = tt.addptr %9, %8 : tensor<16x1x!tt.ptr<f16>>, tensor<16x1xi32>
    %11 = tt.expand_dims %6 {axis = 0 : i32} : tensor<64xi32> -> tensor<1x64xi32>
    %12 = tt.broadcast %10 : tensor<16x1x!tt.ptr<f16>> -> tensor<16x64x!tt.ptr<f16>>
    %13 = tt.broadcast %11 : tensor<1x64xi32> -> tensor<16x64xi32>
    %14 = tt.addptr %12, %13 : tensor<16x64x!tt.ptr<f16>>, tensor<16x64xi32>
    %15 = arith.cmpi slt, %7, %cst_12 : tensor<16x1xi32>
    %16 = tt.broadcast %15 : tensor<16x1xi1> -> tensor<16x64xi1>
    %17 = tt.load %14, %16, %cst_1 : tensor<16x64x!tt.ptr<f16>>
    %18:3 = scf.for %arg4 = %c0_i32 to %c1024_i32 step %c32_i32 iter_args(%arg5 = %cst_11, %arg6 = %cst_10, %arg7 = %cst_9) -> (tensor<16xf32>, tensor<16xf32>, tensor<16x64xf32>)  : i32 {
      %26 = tt.splat %arg4 : i32 -> tensor<32xi32>
      %27 = arith.addi %26, %5 : tensor<32xi32>
      %28 = tt.expand_dims %6 {axis = 1 : i32} : tensor<64xi32> -> tensor<64x1xi32>
      %29 = tt.splat %arg1 : !tt.ptr<f16> -> tensor<64x1x!tt.ptr<f16>>
      %30 = tt.addptr %29, %28 : tensor<64x1x!tt.ptr<f16>>, tensor<64x1xi32>
      %31 = tt.expand_dims %27 {axis = 0 : i32} : tensor<32xi32> -> tensor<1x32xi32>
      %32 = arith.muli %31, %cst_8 : tensor<1x32xi32>
      %33 = tt.broadcast %30 : tensor<64x1x!tt.ptr<f16>> -> tensor<64x32x!tt.ptr<f16>>
      %34 = tt.broadcast %32 : tensor<1x32xi32> -> tensor<64x32xi32>
      %35 = tt.addptr %33, %34 : tensor<64x32x!tt.ptr<f16>>, tensor<64x32xi32>
      %36 = arith.cmpi slt, %31, %cst_7 : tensor<1x32xi32>
      %37 = tt.broadcast %36 : tensor<1x32xi1> -> tensor<64x32xi1>
      %38 = tt.load %35, %37, %cst_0 : tensor<64x32x!tt.ptr<f16>>
      %39 = tt.dot %17, %38, %cst_6, inputPrecision = tf32 : tensor<16x64xf16> * tensor<64x32xf16> -> tensor<16x32xf32>
      %40 = arith.mulf %39, %cst_5 : tensor<16x32xf32>
      %41 = tt.broadcast %36 : tensor<1x32xi1> -> tensor<16x32xi1>
      %42 = arith.select %41, %40, %cst_4 : tensor<16x32xi1>, tensor<16x32xf32>
      %43 = "tt.reduce"(%42) <{axis = 1 : i32}> ({
      ^bb0(%arg8: f32, %arg9: f32):
        %69 = arith.maxnumf %arg8, %arg9 : f32
        tt.reduce.return %69 : f32
      }) : (tensor<16x32xf32>) -> tensor<16xf32>
      %44 = arith.maxnumf %arg5, %43 : tensor<16xf32>
      %45 = arith.subf %arg5, %44 : tensor<16xf32>
      %46 = math.exp2 %45 : tensor<16xf32>
      %47 = tt.expand_dims %44 {axis = 1 : i32} : tensor<16xf32> -> tensor<16x1xf32>
      %48 = tt.broadcast %47 : tensor<16x1xf32> -> tensor<16x32xf32>
      %49 = arith.subf %42, %48 : tensor<16x32xf32>
      %50 = math.exp2 %49 : tensor<16x32xf32>
      %51 = tt.expand_dims %27 {axis = 1 : i32} : tensor<32xi32> -> tensor<32x1xi32>
      %52 = arith.muli %51, %cst_3 : tensor<32x1xi32>
      %53 = tt.splat %arg2 : !tt.ptr<f16> -> tensor<32x1x!tt.ptr<f16>>
      %54 = tt.addptr %53, %52 : tensor<32x1x!tt.ptr<f16>>, tensor<32x1xi32>
      %55 = tt.broadcast %54 : tensor<32x1x!tt.ptr<f16>> -> tensor<32x64x!tt.ptr<f16>>
      %56 = tt.broadcast %11 : tensor<1x64xi32> -> tensor<32x64xi32>
      %57 = tt.addptr %55, %56 : tensor<32x64x!tt.ptr<f16>>, tensor<32x64xi32>
      %58 = arith.cmpi slt, %51, %cst_2 : tensor<32x1xi32>
      %59 = tt.broadcast %58 : tensor<32x1xi1> -> tensor<32x64xi1>
      %60 = tt.load %57, %59, %cst : tensor<32x64x!tt.ptr<f16>>
      %61 = tt.expand_dims %46 {axis = 1 : i32} : tensor<16xf32> -> tensor<16x1xf32>
      %62 = tt.broadcast %61 : tensor<16x1xf32> -> tensor<16x64xf32>
      %63 = arith.mulf %arg7, %62 : tensor<16x64xf32>
      %64 = arith.truncf %50 : tensor<16x32xf32> to tensor<16x32xf16>
      %65 = tt.dot %64, %60, %63, inputPrecision = tf32 : tensor<16x32xf16> * tensor<32x64xf16> -> tensor<16x64xf32>
      %66 = arith.mulf %arg6, %46 : tensor<16xf32>
      %67 = "tt.reduce"(%50) <{axis = 1 : i32}> ({
      ^bb0(%arg8: f32, %arg9: f32):
        %69 = arith.addf %arg8, %arg9 : f32
        tt.reduce.return %69 : f32
      }) : (tensor<16x32xf32>) -> tensor<16xf32>
      %68 = arith.addf %66, %67 : tensor<16xf32>
      scf.yield %44, %68, %65 : tensor<16xf32>, tensor<16xf32>, tensor<16x64xf32>
    }
    %19 = tt.expand_dims %18#1 {axis = 1 : i32} : tensor<16xf32> -> tensor<16x1xf32>
    %20 = tt.broadcast %19 : tensor<16x1xf32> -> tensor<16x64xf32>
    %21 = arith.divf %18#2, %20 : tensor<16x64xf32>
    %22 = tt.splat %arg3 : !tt.ptr<f32> -> tensor<16x1x!tt.ptr<f32>>
    %23 = tt.addptr %22, %8 : tensor<16x1x!tt.ptr<f32>>, tensor<16x1xi32>
    %24 = tt.broadcast %23 : tensor<16x1x!tt.ptr<f32>> -> tensor<16x64x!tt.ptr<f32>>
    %25 = tt.addptr %24, %13 : tensor<16x64x!tt.ptr<f32>>, tensor<16x64xi32>
    tt.store %25, %21, %16 : tensor<16x64x!tt.ptr<f32>>
    tt.return
  }
}
