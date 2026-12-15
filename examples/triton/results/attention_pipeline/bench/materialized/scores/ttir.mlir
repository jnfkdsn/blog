module {
  tt.func public @materialize_scores(%arg0: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %arg1: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %arg2: !tt.ptr<f32> {tt.divisibility = 16 : i32}) attributes {noinline = false} {
    %cst = arith.constant dense<0.000000e+00> : tensor<64x32xf16>
    %cst_0 = arith.constant dense<0.000000e+00> : tensor<16x64xf16>
    %cst_1 = arith.constant dense<1.250000e-01> : tensor<16x32xf32>
    %cst_2 = arith.constant dense<0.000000e+00> : tensor<16x32xf32>
    %cst_3 = arith.constant dense<1024> : tensor<1x32xi32>
    %cst_4 = arith.constant dense<64> : tensor<1x32xi32>
    %cst_5 = arith.constant dense<1024> : tensor<16x1xi32>
    %cst_6 = arith.constant dense<64> : tensor<16x1xi32>
    %c32_i32 = arith.constant 32 : i32
    %c16_i32 = arith.constant 16 : i32
    %0 = tt.get_program_id x : i32
    %1 = arith.muli %0, %c16_i32 : i32
    %2 = tt.make_range {end = 16 : i32, start = 0 : i32} : tensor<16xi32>
    %3 = tt.splat %1 : i32 -> tensor<16xi32>
    %4 = arith.addi %3, %2 : tensor<16xi32>
    %5 = tt.get_program_id y : i32
    %6 = arith.muli %5, %c32_i32 : i32
    %7 = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32>
    %8 = tt.splat %6 : i32 -> tensor<32xi32>
    %9 = arith.addi %8, %7 : tensor<32xi32>
    %10 = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32>
    %11 = tt.expand_dims %4 {axis = 1 : i32} : tensor<16xi32> -> tensor<16x1xi32>
    %12 = arith.muli %11, %cst_6 : tensor<16x1xi32>
    %13 = tt.splat %arg0 : !tt.ptr<f16> -> tensor<16x1x!tt.ptr<f16>>
    %14 = tt.addptr %13, %12 : tensor<16x1x!tt.ptr<f16>>, tensor<16x1xi32>
    %15 = tt.expand_dims %10 {axis = 0 : i32} : tensor<64xi32> -> tensor<1x64xi32>
    %16 = tt.broadcast %14 : tensor<16x1x!tt.ptr<f16>> -> tensor<16x64x!tt.ptr<f16>>
    %17 = tt.broadcast %15 : tensor<1x64xi32> -> tensor<16x64xi32>
    %18 = tt.addptr %16, %17 : tensor<16x64x!tt.ptr<f16>>, tensor<16x64xi32>
    %19 = arith.cmpi slt, %11, %cst_5 : tensor<16x1xi32>
    %20 = tt.broadcast %19 : tensor<16x1xi1> -> tensor<16x64xi1>
    %21 = tt.load %18, %20, %cst_0 : tensor<16x64x!tt.ptr<f16>>
    %22 = tt.expand_dims %10 {axis = 1 : i32} : tensor<64xi32> -> tensor<64x1xi32>
    %23 = tt.splat %arg1 : !tt.ptr<f16> -> tensor<64x1x!tt.ptr<f16>>
    %24 = tt.addptr %23, %22 : tensor<64x1x!tt.ptr<f16>>, tensor<64x1xi32>
    %25 = tt.expand_dims %9 {axis = 0 : i32} : tensor<32xi32> -> tensor<1x32xi32>
    %26 = arith.muli %25, %cst_4 : tensor<1x32xi32>
    %27 = tt.broadcast %24 : tensor<64x1x!tt.ptr<f16>> -> tensor<64x32x!tt.ptr<f16>>
    %28 = tt.broadcast %26 : tensor<1x32xi32> -> tensor<64x32xi32>
    %29 = tt.addptr %27, %28 : tensor<64x32x!tt.ptr<f16>>, tensor<64x32xi32>
    %30 = arith.cmpi slt, %25, %cst_3 : tensor<1x32xi32>
    %31 = tt.broadcast %30 : tensor<1x32xi1> -> tensor<64x32xi1>
    %32 = tt.load %29, %31, %cst : tensor<64x32x!tt.ptr<f16>>
    %33 = tt.dot %21, %32, %cst_2, inputPrecision = tf32 : tensor<16x64xf16> * tensor<64x32xf16> -> tensor<16x32xf32>
    %34 = arith.mulf %33, %cst_1 : tensor<16x32xf32>
    %35 = arith.muli %11, %cst_5 : tensor<16x1xi32>
    %36 = tt.splat %arg2 : !tt.ptr<f32> -> tensor<16x1x!tt.ptr<f32>>
    %37 = tt.addptr %36, %35 : tensor<16x1x!tt.ptr<f32>>, tensor<16x1xi32>
    %38 = tt.broadcast %37 : tensor<16x1x!tt.ptr<f32>> -> tensor<16x32x!tt.ptr<f32>>
    %39 = tt.broadcast %25 : tensor<1x32xi32> -> tensor<16x32xi32>
    %40 = tt.addptr %38, %39 : tensor<16x32x!tt.ptr<f32>>, tensor<16x32xi32>
    %41 = tt.broadcast %19 : tensor<16x1xi1> -> tensor<16x32xi1>
    %42 = tt.broadcast %30 : tensor<1x32xi1> -> tensor<16x32xi1>
    %43 = arith.andi %41, %42 : tensor<16x32xi1>
    tt.store %40, %34, %43 : tensor<16x32x!tt.ptr<f32>>
    tt.return
  }
}
