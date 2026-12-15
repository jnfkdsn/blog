module {
  tt.func public @gemm(%arg0: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %arg1: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %arg2: !tt.ptr<f32> {tt.divisibility = 16 : i32}) attributes {noinline = false} {
    %cst = arith.constant dense<64> : tensor<1x64xi64>
    %cst_0 = arith.constant dense<0> : tensor<1x64xi64>
    %cst_1 = arith.constant dense<128> : tensor<32x1xi64>
    %cst_2 = arith.constant dense<0> : tensor<32x1xi64>
    %cst_3 = arith.constant dense<64> : tensor<32x1xi64>
    %cst_4 = arith.constant dense<128> : tensor<1x32xi64>
    %cst_5 = arith.constant dense<0> : tensor<1x32xi64>
    %cst_6 = arith.constant dense<64> : tensor<64x1xi64>
    %cst_7 = arith.constant dense<0> : tensor<64x1xi64>
    %cst_8 = arith.constant dense<128> : tensor<64x1xi64>
    %cst_9 = arith.constant dense<0.000000e+00> : tensor<32x64xf16>
    %cst_10 = arith.constant dense<0.000000e+00> : tensor<64x32xf16>
    %c32_i32 = arith.constant 32 : i32
    %cst_11 = arith.constant dense<64> : tensor<64x1xi32>
    %c0_i32 = arith.constant 0 : i32
    %cst_12 = arith.constant dense<0.000000e+00> : tensor<64x64xf32>
    %c128_i32 = arith.constant 128 : i32
    %0 = scf.for %arg3 = %c0_i32 to %c128_i32 step %c32_i32 iter_args(%arg4 = %cst_12) -> (tensor<64x64xf32>)  : i32 {
      %10 = arith.extsi %arg3 : i32 to i64
      %11 = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32>
      %12 = arith.extsi %11 : tensor<64xi32> to tensor<64xi64>
      %13 = tt.expand_dims %12 {axis = 1 : i32} : tensor<64xi64> -> tensor<64x1xi64>
      %14 = tt.splat %10 : i64 -> tensor<32xi64>
      %15 = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32>
      %16 = arith.extsi %15 : tensor<32xi32> to tensor<32xi64>
      %17 = arith.addi %14, %16 : tensor<32xi64>
      %18 = tt.expand_dims %17 {axis = 0 : i32} : tensor<32xi64> -> tensor<1x32xi64>
      %19 = tt.splat %arg0 : !tt.ptr<f16> -> tensor<64x32x!tt.ptr<f16>>
      %20 = arith.muli %13, %cst_8 : tensor<64x1xi64>
      %21 = tt.broadcast %20 : tensor<64x1xi64> -> tensor<64x32xi64>
      %22 = tt.broadcast %18 : tensor<1x32xi64> -> tensor<64x32xi64>
      %23 = arith.addi %21, %22 : tensor<64x32xi64>
      %24 = tt.addptr %19, %23 : tensor<64x32x!tt.ptr<f16>>, tensor<64x32xi64>
      %25 = arith.cmpi sge, %13, %cst_7 : tensor<64x1xi64>
      %26 = arith.cmpi slt, %13, %cst_6 : tensor<64x1xi64>
      %27 = arith.andi %25, %26 : tensor<64x1xi1>
      %28 = tt.broadcast %27 : tensor<64x1xi1> -> tensor<64x32xi1>
      %29 = arith.cmpi sge, %18, %cst_5 : tensor<1x32xi64>
      %30 = arith.cmpi slt, %18, %cst_4 : tensor<1x32xi64>
      %31 = arith.andi %29, %30 : tensor<1x32xi1>
      %32 = tt.broadcast %31 : tensor<1x32xi1> -> tensor<64x32xi1>
      %33 = arith.andi %28, %32 : tensor<64x32xi1>
      %34 = tt.load %24, %33, %cst_10 : tensor<64x32x!tt.ptr<f16>>
      %35 = tt.expand_dims %17 {axis = 1 : i32} : tensor<32xi64> -> tensor<32x1xi64>
      %36 = tt.expand_dims %12 {axis = 0 : i32} : tensor<64xi64> -> tensor<1x64xi64>
      %37 = tt.splat %arg1 : !tt.ptr<f16> -> tensor<32x64x!tt.ptr<f16>>
      %38 = arith.muli %35, %cst_3 : tensor<32x1xi64>
      %39 = tt.broadcast %38 : tensor<32x1xi64> -> tensor<32x64xi64>
      %40 = tt.broadcast %36 : tensor<1x64xi64> -> tensor<32x64xi64>
      %41 = arith.addi %39, %40 : tensor<32x64xi64>
      %42 = tt.addptr %37, %41 : tensor<32x64x!tt.ptr<f16>>, tensor<32x64xi64>
      %43 = arith.cmpi sge, %35, %cst_2 : tensor<32x1xi64>
      %44 = arith.cmpi slt, %35, %cst_1 : tensor<32x1xi64>
      %45 = arith.andi %43, %44 : tensor<32x1xi1>
      %46 = tt.broadcast %45 : tensor<32x1xi1> -> tensor<32x64xi1>
      %47 = arith.cmpi sge, %36, %cst_0 : tensor<1x64xi64>
      %48 = arith.cmpi slt, %36, %cst : tensor<1x64xi64>
      %49 = arith.andi %47, %48 : tensor<1x64xi1>
      %50 = tt.broadcast %49 : tensor<1x64xi1> -> tensor<32x64xi1>
      %51 = arith.andi %46, %50 : tensor<32x64xi1>
      %52 = tt.load %42, %51, %cst_9 : tensor<32x64x!tt.ptr<f16>>
      %53 = tt.dot %34, %52, %arg4, inputPrecision = tf32 : tensor<64x32xf16> * tensor<32x64xf16> -> tensor<64x64xf32>
      scf.yield %53 : tensor<64x64xf32>
    }
    %1 = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32>
    %2 = tt.expand_dims %1 {axis = 1 : i32} : tensor<64xi32> -> tensor<64x1xi32>
    %3 = arith.muli %2, %cst_11 : tensor<64x1xi32>
    %4 = tt.expand_dims %1 {axis = 0 : i32} : tensor<64xi32> -> tensor<1x64xi32>
    %5 = tt.broadcast %3 : tensor<64x1xi32> -> tensor<64x64xi32>
    %6 = tt.broadcast %4 : tensor<1x64xi32> -> tensor<64x64xi32>
    %7 = arith.addi %5, %6 : tensor<64x64xi32>
    %8 = tt.splat %arg2 : !tt.ptr<f32> -> tensor<64x64x!tt.ptr<f32>>
    %9 = tt.addptr %8, %7 : tensor<64x64x!tt.ptr<f32>>, tensor<64x64xi32>
    tt.store %9, %0 : tensor<64x64x!tt.ptr<f32>>
    tt.return
  }
}
