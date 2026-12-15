module {
  tt.func public @attention(%arg0: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %arg1: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %arg2: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %arg3: !tt.ptr<f32> {tt.divisibility = 16 : i32}) attributes {noinline = false} {
    %cst = arith.constant dense<0.000000e+00> : tensor<64x64xf16>
    %c64_i32 = arith.constant 64 : i32
    %c1024_i32 = arith.constant 1024 : i32
    %c0_i32 = arith.constant 0 : i32
    %cst_0 = arith.constant dense<0.000000e+00> : tensor<16x64xf16>
    %cst_1 = arith.constant dense<1024> : tensor<64x1xi32>
    %cst_2 = arith.constant dense<64> : tensor<64x1xi32>
    %cst_3 = arith.constant dense<0xFF800000> : tensor<16x64xf32>
    %cst_4 = arith.constant dense<0.180336878> : tensor<16x64xf32>
    %cst_5 = arith.constant dense<1024> : tensor<1x64xi32>
    %cst_6 = arith.constant dense<64> : tensor<1x64xi32>
    %cst_7 = arith.constant dense<0.000000e+00> : tensor<16x64xf32>
    %cst_8 = arith.constant dense<0.000000e+00> : tensor<16xf32>
    %cst_9 = arith.constant dense<0xFF800000> : tensor<16xf32>
    %cst_10 = arith.constant dense<1024> : tensor<16x1xi32>
    %cst_11 = arith.constant dense<64> : tensor<16x1xi32>
    %c16_i32 = arith.constant 16 : i32
    %0 = tt.get_program_id x : i32
    %1 = arith.muli %0, %c16_i32 : i32
    %2 = tt.make_range {end = 16 : i32, start = 0 : i32} : tensor<16xi32>
    %3 = tt.splat %1 : i32 -> tensor<16xi32>
    %4 = arith.addi %3, %2 : tensor<16xi32>
    %5 = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32>
    %6 = tt.expand_dims %4 {axis = 1 : i32} : tensor<16xi32> -> tensor<16x1xi32>
    %7 = arith.muli %6, %cst_11 : tensor<16x1xi32>
    %8 = tt.splat %arg0 : !tt.ptr<f16> -> tensor<16x1x!tt.ptr<f16>>
    %9 = tt.addptr %8, %7 : tensor<16x1x!tt.ptr<f16>>, tensor<16x1xi32>
    %10 = tt.expand_dims %5 {axis = 0 : i32} : tensor<64xi32> -> tensor<1x64xi32>
    %11 = tt.broadcast %9 : tensor<16x1x!tt.ptr<f16>> -> tensor<16x64x!tt.ptr<f16>>
    %12 = tt.broadcast %10 : tensor<1x64xi32> -> tensor<16x64xi32>
    %13 = tt.addptr %11, %12 : tensor<16x64x!tt.ptr<f16>>, tensor<16x64xi32>
    %14 = arith.cmpi slt, %6, %cst_10 : tensor<16x1xi32>
    %15 = tt.broadcast %14 : tensor<16x1xi1> -> tensor<16x64xi1>
    %16 = tt.load %13, %15, %cst_0 : tensor<16x64x!tt.ptr<f16>>
    %17:3 = scf.for %arg4 = %c0_i32 to %c1024_i32 step %c64_i32 iter_args(%arg5 = %cst_9, %arg6 = %cst_8, %arg7 = %cst_7) -> (tensor<16xf32>, tensor<16xf32>, tensor<16x64xf32>)  : i32 {
      %25 = tt.splat %arg4 : i32 -> tensor<64xi32>
      %26 = arith.addi %25, %5 : tensor<64xi32>
      %27 = tt.expand_dims %5 {axis = 1 : i32} : tensor<64xi32> -> tensor<64x1xi32>
      %28 = tt.splat %arg1 : !tt.ptr<f16> -> tensor<64x1x!tt.ptr<f16>>
      %29 = tt.addptr %28, %27 : tensor<64x1x!tt.ptr<f16>>, tensor<64x1xi32>
      %30 = tt.expand_dims %26 {axis = 0 : i32} : tensor<64xi32> -> tensor<1x64xi32>
      %31 = arith.muli %30, %cst_6 : tensor<1x64xi32>
      %32 = tt.broadcast %29 : tensor<64x1x!tt.ptr<f16>> -> tensor<64x64x!tt.ptr<f16>>
      %33 = tt.broadcast %31 : tensor<1x64xi32> -> tensor<64x64xi32>
      %34 = tt.addptr %32, %33 : tensor<64x64x!tt.ptr<f16>>, tensor<64x64xi32>
      %35 = arith.cmpi slt, %30, %cst_5 : tensor<1x64xi32>
      %36 = tt.broadcast %35 : tensor<1x64xi1> -> tensor<64x64xi1>
      %37 = tt.load %34, %36, %cst : tensor<64x64x!tt.ptr<f16>>
      %38 = tt.dot %16, %37, %cst_7, inputPrecision = tf32 : tensor<16x64xf16> * tensor<64x64xf16> -> tensor<16x64xf32>
      %39 = arith.mulf %38, %cst_4 : tensor<16x64xf32>
      %40 = tt.broadcast %35 : tensor<1x64xi1> -> tensor<16x64xi1>
      %41 = arith.select %40, %39, %cst_3 : tensor<16x64xi1>, tensor<16x64xf32>
      %42 = "tt.reduce"(%41) <{axis = 1 : i32}> ({
      ^bb0(%arg8: f32, %arg9: f32):
        %68 = arith.maxnumf %arg8, %arg9 : f32
        tt.reduce.return %68 : f32
      }) : (tensor<16x64xf32>) -> tensor<16xf32>
      %43 = arith.maxnumf %arg5, %42 : tensor<16xf32>
      %44 = arith.subf %arg5, %43 : tensor<16xf32>
      %45 = math.exp2 %44 : tensor<16xf32>
      %46 = tt.expand_dims %43 {axis = 1 : i32} : tensor<16xf32> -> tensor<16x1xf32>
      %47 = tt.broadcast %46 : tensor<16x1xf32> -> tensor<16x64xf32>
      %48 = arith.subf %41, %47 : tensor<16x64xf32>
      %49 = math.exp2 %48 : tensor<16x64xf32>
      %50 = tt.expand_dims %26 {axis = 1 : i32} : tensor<64xi32> -> tensor<64x1xi32>
      %51 = arith.muli %50, %cst_2 : tensor<64x1xi32>
      %52 = tt.splat %arg2 : !tt.ptr<f16> -> tensor<64x1x!tt.ptr<f16>>
      %53 = tt.addptr %52, %51 : tensor<64x1x!tt.ptr<f16>>, tensor<64x1xi32>
      %54 = tt.broadcast %53 : tensor<64x1x!tt.ptr<f16>> -> tensor<64x64x!tt.ptr<f16>>
      %55 = tt.broadcast %10 : tensor<1x64xi32> -> tensor<64x64xi32>
      %56 = tt.addptr %54, %55 : tensor<64x64x!tt.ptr<f16>>, tensor<64x64xi32>
      %57 = arith.cmpi slt, %50, %cst_1 : tensor<64x1xi32>
      %58 = tt.broadcast %57 : tensor<64x1xi1> -> tensor<64x64xi1>
      %59 = tt.load %56, %58, %cst : tensor<64x64x!tt.ptr<f16>>
      %60 = tt.expand_dims %45 {axis = 1 : i32} : tensor<16xf32> -> tensor<16x1xf32>
      %61 = tt.broadcast %60 : tensor<16x1xf32> -> tensor<16x64xf32>
      %62 = arith.mulf %arg7, %61 : tensor<16x64xf32>
      %63 = arith.truncf %49 : tensor<16x64xf32> to tensor<16x64xf16>
      %64 = tt.dot %63, %59, %62, inputPrecision = tf32 : tensor<16x64xf16> * tensor<64x64xf16> -> tensor<16x64xf32>
      %65 = arith.mulf %arg6, %45 : tensor<16xf32>
      %66 = "tt.reduce"(%49) <{axis = 1 : i32}> ({
      ^bb0(%arg8: f32, %arg9: f32):
        %68 = arith.addf %arg8, %arg9 : f32
        tt.reduce.return %68 : f32
      }) : (tensor<16x64xf32>) -> tensor<16xf32>
      %67 = arith.addf %65, %66 : tensor<16xf32>
      scf.yield %43, %67, %64 : tensor<16xf32>, tensor<16xf32>, tensor<16x64xf32>
    }
    %18 = tt.expand_dims %17#1 {axis = 1 : i32} : tensor<16xf32> -> tensor<16x1xf32>
    %19 = tt.broadcast %18 : tensor<16x1xf32> -> tensor<16x64xf32>
    %20 = arith.divf %17#2, %19 : tensor<16x64xf32>
    %21 = tt.splat %arg3 : !tt.ptr<f32> -> tensor<16x1x!tt.ptr<f32>>
    %22 = tt.addptr %21, %7 : tensor<16x1x!tt.ptr<f32>>, tensor<16x1xi32>
    %23 = tt.broadcast %22 : tensor<16x1x!tt.ptr<f32>> -> tensor<16x64x!tt.ptr<f32>>
    %24 = tt.addptr %23, %12 : tensor<16x64x!tt.ptr<f32>>, tensor<16x64xi32>
    tt.store %24, %20, %15 : tensor<16x64x!tt.ptr<f32>>
    tt.return
  }
}
