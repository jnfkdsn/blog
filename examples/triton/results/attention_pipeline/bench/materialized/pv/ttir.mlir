module {
  tt.func public @matmul(%arg0: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %arg1: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %arg2: !tt.ptr<f32> {tt.divisibility = 16 : i32}, %arg3: !tt.ptr<f32> {tt.divisibility = 16 : i32}) attributes {noinline = false} {
    %cst = arith.constant dense<0.000000e+00> : tensor<32x64xf16>
    %cst_0 = arith.constant dense<0.000000e+00> : tensor<16x32xf16>
    %c32_i32 = arith.constant 32 : i32
    %c1024_i32 = arith.constant 1024 : i32
    %c0_i32 = arith.constant 0 : i32
    %cst_1 = arith.constant dense<64> : tensor<16x1xi32>
    %cst_2 = arith.constant dense<64> : tensor<1x64xi32>
    %cst_3 = arith.constant dense<1024> : tensor<32x1xi32>
    %cst_4 = arith.constant dense<64> : tensor<32x1xi32>
    %cst_5 = arith.constant dense<1024> : tensor<1x32xi32>
    %cst_6 = arith.constant dense<1024> : tensor<16x1xi32>
    %cst_7 = arith.constant dense<0.000000e+00> : tensor<16x64xf32>
    %c64_i32 = arith.constant 64 : i32
    %c16_i32 = arith.constant 16 : i32
    %0 = tt.get_program_id x : i32
    %1 = arith.muli %0, %c16_i32 : i32
    %2 = tt.make_range {end = 16 : i32, start = 0 : i32} : tensor<16xi32>
    %3 = tt.splat %1 : i32 -> tensor<16xi32>
    %4 = arith.addi %3, %2 : tensor<16xi32>
    %5 = tt.get_program_id y : i32
    %6 = arith.muli %5, %c64_i32 : i32
    %7 = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32>
    %8 = tt.splat %6 : i32 -> tensor<64xi32>
    %9 = arith.addi %8, %7 : tensor<64xi32>
    %10 = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32>
    %11 = scf.for %arg4 = %c0_i32 to %c1024_i32 step %c32_i32 iter_args(%arg5 = %cst_7) -> (tensor<16x64xf32>)  : i32 {
      %25 = tt.splat %arg4 : i32 -> tensor<32xi32>
      %26 = arith.addi %25, %10 : tensor<32xi32>
      %27 = tt.expand_dims %4 {axis = 1 : i32} : tensor<16xi32> -> tensor<16x1xi32>
      %28 = arith.muli %27, %cst_6 : tensor<16x1xi32>
      %29 = tt.splat %arg0 : !tt.ptr<f16> -> tensor<16x1x!tt.ptr<f16>>
      %30 = tt.addptr %29, %28 : tensor<16x1x!tt.ptr<f16>>, tensor<16x1xi32>
      %31 = tt.expand_dims %26 {axis = 0 : i32} : tensor<32xi32> -> tensor<1x32xi32>
      %32 = tt.broadcast %30 : tensor<16x1x!tt.ptr<f16>> -> tensor<16x32x!tt.ptr<f16>>
      %33 = tt.broadcast %31 : tensor<1x32xi32> -> tensor<16x32xi32>
      %34 = tt.addptr %32, %33 : tensor<16x32x!tt.ptr<f16>>, tensor<16x32xi32>
      %35 = arith.cmpi slt, %27, %cst_6 : tensor<16x1xi32>
      %36 = arith.cmpi slt, %31, %cst_5 : tensor<1x32xi32>
      %37 = tt.broadcast %35 : tensor<16x1xi1> -> tensor<16x32xi1>
      %38 = tt.broadcast %36 : tensor<1x32xi1> -> tensor<16x32xi1>
      %39 = arith.andi %37, %38 : tensor<16x32xi1>
      %40 = tt.load %34, %39, %cst_0 : tensor<16x32x!tt.ptr<f16>>
      %41 = tt.expand_dims %26 {axis = 1 : i32} : tensor<32xi32> -> tensor<32x1xi32>
      %42 = arith.muli %41, %cst_4 : tensor<32x1xi32>
      %43 = tt.splat %arg1 : !tt.ptr<f16> -> tensor<32x1x!tt.ptr<f16>>
      %44 = tt.addptr %43, %42 : tensor<32x1x!tt.ptr<f16>>, tensor<32x1xi32>
      %45 = tt.expand_dims %9 {axis = 0 : i32} : tensor<64xi32> -> tensor<1x64xi32>
      %46 = tt.broadcast %44 : tensor<32x1x!tt.ptr<f16>> -> tensor<32x64x!tt.ptr<f16>>
      %47 = tt.broadcast %45 : tensor<1x64xi32> -> tensor<32x64xi32>
      %48 = tt.addptr %46, %47 : tensor<32x64x!tt.ptr<f16>>, tensor<32x64xi32>
      %49 = arith.cmpi slt, %41, %cst_3 : tensor<32x1xi32>
      %50 = arith.cmpi slt, %45, %cst_2 : tensor<1x64xi32>
      %51 = tt.broadcast %49 : tensor<32x1xi1> -> tensor<32x64xi1>
      %52 = tt.broadcast %50 : tensor<1x64xi1> -> tensor<32x64xi1>
      %53 = arith.andi %51, %52 : tensor<32x64xi1>
      %54 = tt.load %48, %53, %cst : tensor<32x64x!tt.ptr<f16>>
      %55 = tt.dot %40, %54, %arg5, inputPrecision = tf32 : tensor<16x32xf16> * tensor<32x64xf16> -> tensor<16x64xf32>
      scf.yield %55 : tensor<16x64xf32>
    }
    %12 = tt.expand_dims %4 {axis = 1 : i32} : tensor<16xi32> -> tensor<16x1xi32>
    %13 = arith.muli %12, %cst_1 : tensor<16x1xi32>
    %14 = tt.splat %arg3 : !tt.ptr<f32> -> tensor<16x1x!tt.ptr<f32>>
    %15 = tt.addptr %14, %13 : tensor<16x1x!tt.ptr<f32>>, tensor<16x1xi32>
    %16 = tt.expand_dims %9 {axis = 0 : i32} : tensor<64xi32> -> tensor<1x64xi32>
    %17 = tt.broadcast %15 : tensor<16x1x!tt.ptr<f32>> -> tensor<16x64x!tt.ptr<f32>>
    %18 = tt.broadcast %16 : tensor<1x64xi32> -> tensor<16x64xi32>
    %19 = tt.addptr %17, %18 : tensor<16x64x!tt.ptr<f32>>, tensor<16x64xi32>
    %20 = arith.cmpi slt, %12, %cst_6 : tensor<16x1xi32>
    %21 = arith.cmpi slt, %16, %cst_2 : tensor<1x64xi32>
    %22 = tt.broadcast %20 : tensor<16x1xi1> -> tensor<16x64xi1>
    %23 = tt.broadcast %21 : tensor<1x64xi1> -> tensor<16x64xi1>
    %24 = arith.andi %22, %23 : tensor<16x64xi1>
    tt.store %19, %11, %24 : tensor<16x64x!tt.ptr<f32>>
    tt.return
  }
}
