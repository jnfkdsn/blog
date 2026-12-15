module {
  tt.func public @matmul(%arg0: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %arg1: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %arg2: !tt.ptr<f32> {tt.divisibility = 16 : i32}, %arg3: !tt.ptr<f32> {tt.divisibility = 16 : i32}) attributes {noinline = false} {
    %cst = arith.constant dense<0.000000e+00> : tensor<64xf32>
    %cst_0 = arith.constant dense<0.000000e+00> : tensor<32x64xf16>
    %cst_1 = arith.constant dense<0.000000e+00> : tensor<32x32xf16>
    %c128_i32 = arith.constant 128 : i32
    %c0_i32 = arith.constant 0 : i32
    %cst_2 = arith.constant dense<128> : tensor<64xi32>
    %cst_3 = arith.constant dense<128> : tensor<1x64xi32>
    %cst_4 = arith.constant dense<128> : tensor<1x32xi32>
    %cst_5 = arith.constant dense<64> : tensor<32x1xi32>
    %cst_6 = arith.constant dense<128> : tensor<32x1xi32>
    %cst_7 = arith.constant dense<0.000000e+00> : tensor<32x64xf32>
    %c64_i32 = arith.constant 64 : i32
    %c32_i32 = arith.constant 32 : i32
    %0 = tt.get_program_id x : i32
    %1 = arith.muli %0, %c32_i32 : i32
    %2 = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32>
    %3 = tt.splat %1 : i32 -> tensor<32xi32>
    %4 = arith.addi %3, %2 : tensor<32xi32>
    %5 = tt.get_program_id y : i32
    %6 = arith.muli %5, %c64_i32 : i32
    %7 = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32>
    %8 = tt.splat %6 : i32 -> tensor<64xi32>
    %9 = arith.addi %8, %7 : tensor<64xi32>
    %10 = scf.for %arg4 = %c0_i32 to %c128_i32 step %c32_i32 iter_args(%arg5 = %cst_7) -> (tensor<32x64xf32>)  : i32 {
      %32 = tt.splat %arg4 : i32 -> tensor<32xi32>
      %33 = arith.addi %32, %2 : tensor<32xi32>
      %34 = tt.expand_dims %4 {axis = 1 : i32} : tensor<32xi32> -> tensor<32x1xi32>
      %35 = arith.muli %34, %cst_6 : tensor<32x1xi32>
      %36 = tt.splat %arg0 : !tt.ptr<f16> -> tensor<32x1x!tt.ptr<f16>>
      %37 = tt.addptr %36, %35 : tensor<32x1x!tt.ptr<f16>>, tensor<32x1xi32>
      %38 = tt.expand_dims %33 {axis = 0 : i32} : tensor<32xi32> -> tensor<1x32xi32>
      %39 = tt.broadcast %37 : tensor<32x1x!tt.ptr<f16>> -> tensor<32x32x!tt.ptr<f16>>
      %40 = tt.broadcast %38 : tensor<1x32xi32> -> tensor<32x32xi32>
      %41 = tt.addptr %39, %40 : tensor<32x32x!tt.ptr<f16>>, tensor<32x32xi32>
      %42 = arith.cmpi slt, %34, %cst_5 : tensor<32x1xi32>
      %43 = arith.cmpi slt, %38, %cst_4 : tensor<1x32xi32>
      %44 = tt.broadcast %42 : tensor<32x1xi1> -> tensor<32x32xi1>
      %45 = tt.broadcast %43 : tensor<1x32xi1> -> tensor<32x32xi1>
      %46 = arith.andi %44, %45 : tensor<32x32xi1>
      %47 = tt.load %41, %46, %cst_1 : tensor<32x32x!tt.ptr<f16>>
      %48 = tt.expand_dims %33 {axis = 1 : i32} : tensor<32xi32> -> tensor<32x1xi32>
      %49 = arith.muli %48, %cst_6 : tensor<32x1xi32>
      %50 = tt.splat %arg1 : !tt.ptr<f16> -> tensor<32x1x!tt.ptr<f16>>
      %51 = tt.addptr %50, %49 : tensor<32x1x!tt.ptr<f16>>, tensor<32x1xi32>
      %52 = tt.expand_dims %9 {axis = 0 : i32} : tensor<64xi32> -> tensor<1x64xi32>
      %53 = tt.broadcast %51 : tensor<32x1x!tt.ptr<f16>> -> tensor<32x64x!tt.ptr<f16>>
      %54 = tt.broadcast %52 : tensor<1x64xi32> -> tensor<32x64xi32>
      %55 = tt.addptr %53, %54 : tensor<32x64x!tt.ptr<f16>>, tensor<32x64xi32>
      %56 = arith.cmpi slt, %48, %cst_6 : tensor<32x1xi32>
      %57 = arith.cmpi slt, %52, %cst_3 : tensor<1x64xi32>
      %58 = tt.broadcast %56 : tensor<32x1xi1> -> tensor<32x64xi1>
      %59 = tt.broadcast %57 : tensor<1x64xi1> -> tensor<32x64xi1>
      %60 = arith.andi %58, %59 : tensor<32x64xi1>
      %61 = tt.load %55, %60, %cst_0 : tensor<32x64x!tt.ptr<f16>>
      %62 = tt.dot %47, %61, %arg5, inputPrecision = tf32 : tensor<32x32xf16> * tensor<32x64xf16> -> tensor<32x64xf32>
      scf.yield %62 : tensor<32x64xf32>
    }
    %11 = tt.splat %arg2 : !tt.ptr<f32> -> tensor<64x!tt.ptr<f32>>
    %12 = tt.addptr %11, %9 : tensor<64x!tt.ptr<f32>>, tensor<64xi32>
    %13 = arith.cmpi slt, %9, %cst_2 : tensor<64xi32>
    %14 = tt.load %12, %13, %cst : tensor<64x!tt.ptr<f32>>
    %15 = tt.expand_dims %14 {axis = 0 : i32} : tensor<64xf32> -> tensor<1x64xf32>
    %16 = tt.broadcast %15 : tensor<1x64xf32> -> tensor<32x64xf32>
    %17 = arith.addf %10, %16 : tensor<32x64xf32>
    %18 = arith.maxnumf %17, %cst_7 : tensor<32x64xf32>
    %19 = tt.expand_dims %4 {axis = 1 : i32} : tensor<32xi32> -> tensor<32x1xi32>
    %20 = arith.muli %19, %cst_6 : tensor<32x1xi32>
    %21 = tt.splat %arg3 : !tt.ptr<f32> -> tensor<32x1x!tt.ptr<f32>>
    %22 = tt.addptr %21, %20 : tensor<32x1x!tt.ptr<f32>>, tensor<32x1xi32>
    %23 = tt.expand_dims %9 {axis = 0 : i32} : tensor<64xi32> -> tensor<1x64xi32>
    %24 = tt.broadcast %22 : tensor<32x1x!tt.ptr<f32>> -> tensor<32x64x!tt.ptr<f32>>
    %25 = tt.broadcast %23 : tensor<1x64xi32> -> tensor<32x64xi32>
    %26 = tt.addptr %24, %25 : tensor<32x64x!tt.ptr<f32>>, tensor<32x64xi32>
    %27 = arith.cmpi slt, %19, %cst_5 : tensor<32x1xi32>
    %28 = arith.cmpi slt, %23, %cst_3 : tensor<1x64xi32>
    %29 = tt.broadcast %27 : tensor<32x1xi1> -> tensor<32x64xi1>
    %30 = tt.broadcast %28 : tensor<1x64xi1> -> tensor<32x64xi1>
    %31 = arith.andi %29, %30 : tensor<32x64xi1>
    tt.store %26, %18, %31 : tensor<32x64x!tt.ptr<f32>>
    tt.return
  }
}
