module {
  tt.func public @matmul(%arg0: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %arg1: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %arg2: !tt.ptr<f32> {tt.divisibility = 16 : i32}, %arg3: !tt.ptr<f32> {tt.divisibility = 16 : i32}) attributes {noinline = false} {
    %cst = arith.constant dense<0.000000e+00> : tensor<32x64xf16>
    %cst_0 = arith.constant dense<0.000000e+00> : tensor<32x32xf16>
    %c512_i32 = arith.constant 512 : i32
    %c0_i32 = arith.constant 0 : i32
    %cst_1 = arith.constant dense<1024> : tensor<1x64xi32>
    %cst_2 = arith.constant dense<512> : tensor<1x32xi32>
    %cst_3 = arith.constant dense<1024> : tensor<32x1xi32>
    %cst_4 = arith.constant dense<512> : tensor<32x1xi32>
    %cst_5 = arith.constant dense<0.000000e+00> : tensor<32x64xf32>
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
    %10 = scf.for %arg4 = %c0_i32 to %c512_i32 step %c32_i32 iter_args(%arg5 = %cst_5) -> (tensor<32x64xf32>)  : i32 {
      %24 = tt.splat %arg4 : i32 -> tensor<32xi32>
      %25 = arith.addi %24, %2 : tensor<32xi32>
      %26 = tt.expand_dims %4 {axis = 1 : i32} : tensor<32xi32> -> tensor<32x1xi32>
      %27 = arith.muli %26, %cst_4 : tensor<32x1xi32>
      %28 = tt.splat %arg0 : !tt.ptr<f16> -> tensor<32x1x!tt.ptr<f16>>
      %29 = tt.addptr %28, %27 : tensor<32x1x!tt.ptr<f16>>, tensor<32x1xi32>
      %30 = tt.expand_dims %25 {axis = 0 : i32} : tensor<32xi32> -> tensor<1x32xi32>
      %31 = tt.broadcast %29 : tensor<32x1x!tt.ptr<f16>> -> tensor<32x32x!tt.ptr<f16>>
      %32 = tt.broadcast %30 : tensor<1x32xi32> -> tensor<32x32xi32>
      %33 = tt.addptr %31, %32 : tensor<32x32x!tt.ptr<f16>>, tensor<32x32xi32>
      %34 = arith.cmpi slt, %26, %cst_3 : tensor<32x1xi32>
      %35 = arith.cmpi slt, %30, %cst_2 : tensor<1x32xi32>
      %36 = tt.broadcast %34 : tensor<32x1xi1> -> tensor<32x32xi1>
      %37 = tt.broadcast %35 : tensor<1x32xi1> -> tensor<32x32xi1>
      %38 = arith.andi %36, %37 : tensor<32x32xi1>
      %39 = tt.load %33, %38, %cst_0 : tensor<32x32x!tt.ptr<f16>>
      %40 = tt.expand_dims %25 {axis = 1 : i32} : tensor<32xi32> -> tensor<32x1xi32>
      %41 = arith.muli %40, %cst_3 : tensor<32x1xi32>
      %42 = tt.splat %arg1 : !tt.ptr<f16> -> tensor<32x1x!tt.ptr<f16>>
      %43 = tt.addptr %42, %41 : tensor<32x1x!tt.ptr<f16>>, tensor<32x1xi32>
      %44 = tt.expand_dims %9 {axis = 0 : i32} : tensor<64xi32> -> tensor<1x64xi32>
      %45 = tt.broadcast %43 : tensor<32x1x!tt.ptr<f16>> -> tensor<32x64x!tt.ptr<f16>>
      %46 = tt.broadcast %44 : tensor<1x64xi32> -> tensor<32x64xi32>
      %47 = tt.addptr %45, %46 : tensor<32x64x!tt.ptr<f16>>, tensor<32x64xi32>
      %48 = arith.cmpi slt, %40, %cst_4 : tensor<32x1xi32>
      %49 = arith.cmpi slt, %44, %cst_1 : tensor<1x64xi32>
      %50 = tt.broadcast %48 : tensor<32x1xi1> -> tensor<32x64xi1>
      %51 = tt.broadcast %49 : tensor<1x64xi1> -> tensor<32x64xi1>
      %52 = arith.andi %50, %51 : tensor<32x64xi1>
      %53 = tt.load %47, %52, %cst : tensor<32x64x!tt.ptr<f16>>
      %54 = tt.dot %39, %53, %arg5, inputPrecision = tf32 : tensor<32x32xf16> * tensor<32x64xf16> -> tensor<32x64xf32>
      scf.yield %54 : tensor<32x64xf32>
    }
    %11 = tt.expand_dims %4 {axis = 1 : i32} : tensor<32xi32> -> tensor<32x1xi32>
    %12 = arith.muli %11, %cst_3 : tensor<32x1xi32>
    %13 = tt.splat %arg3 : !tt.ptr<f32> -> tensor<32x1x!tt.ptr<f32>>
    %14 = tt.addptr %13, %12 : tensor<32x1x!tt.ptr<f32>>, tensor<32x1xi32>
    %15 = tt.expand_dims %9 {axis = 0 : i32} : tensor<64xi32> -> tensor<1x64xi32>
    %16 = tt.broadcast %14 : tensor<32x1x!tt.ptr<f32>> -> tensor<32x64x!tt.ptr<f32>>
    %17 = tt.broadcast %15 : tensor<1x64xi32> -> tensor<32x64xi32>
    %18 = tt.addptr %16, %17 : tensor<32x64x!tt.ptr<f32>>, tensor<32x64xi32>
    %19 = arith.cmpi slt, %11, %cst_3 : tensor<32x1xi32>
    %20 = arith.cmpi slt, %15, %cst_1 : tensor<1x64xi32>
    %21 = tt.broadcast %19 : tensor<32x1xi1> -> tensor<32x64xi1>
    %22 = tt.broadcast %20 : tensor<1x64xi1> -> tensor<32x64xi1>
    %23 = arith.andi %21, %22 : tensor<32x64xi1>
    tt.store %18, %10, %23 : tensor<32x64x!tt.ptr<f32>>
    tt.return
  }
}
