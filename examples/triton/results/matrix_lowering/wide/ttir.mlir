module {
  tt.func public @matmul(%arg0: !tt.ptr<f16>, %arg1: !tt.ptr<f16>, %arg2: !tt.ptr<f32>, %arg3: !tt.ptr<f32>, %arg4: i32, %arg5: i32, %arg6: i32) attributes {noinline = false} {
    %cst = arith.constant dense<0.000000e+00> : tensor<32x64xf16>
    %cst_0 = arith.constant dense<0.000000e+00> : tensor<32x32xf16>
    %cst_1 = arith.constant dense<0.000000e+00> : tensor<32x64xf32>
    %cst_2 = arith.constant dense<64> : tensor<32x1xi32>
    %cst_3 = arith.constant dense<32> : tensor<32x1xi32>
    %0 = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32>
    %1 = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32>
    %2 = tt.expand_dims %0 {axis = 1 : i32} : tensor<32xi32> -> tensor<32x1xi32>
    %3 = arith.muli %2, %cst_3 : tensor<32x1xi32>
    %4 = tt.splat %arg0 : !tt.ptr<f16> -> tensor<32x1x!tt.ptr<f16>>
    %5 = tt.addptr %4, %3 : tensor<32x1x!tt.ptr<f16>>, tensor<32x1xi32>
    %6 = tt.expand_dims %0 {axis = 0 : i32} : tensor<32xi32> -> tensor<1x32xi32>
    %7 = tt.broadcast %5 : tensor<32x1x!tt.ptr<f16>> -> tensor<32x32x!tt.ptr<f16>>
    %8 = tt.broadcast %6 : tensor<1x32xi32> -> tensor<32x32xi32>
    %9 = tt.addptr %7, %8 : tensor<32x32x!tt.ptr<f16>>, tensor<32x32xi32>
    %10 = tt.splat %arg4 : i32 -> tensor<32x1xi32>
    %11 = arith.cmpi slt, %2, %10 : tensor<32x1xi32>
    %12 = tt.splat %arg6 : i32 -> tensor<1x32xi32>
    %13 = arith.cmpi slt, %6, %12 : tensor<1x32xi32>
    %14 = tt.broadcast %11 : tensor<32x1xi1> -> tensor<32x32xi1>
    %15 = tt.broadcast %13 : tensor<1x32xi1> -> tensor<32x32xi1>
    %16 = arith.andi %14, %15 : tensor<32x32xi1>
    %17 = tt.load %9, %16, %cst_0 : tensor<32x32x!tt.ptr<f16>>
    %18 = arith.muli %2, %cst_2 : tensor<32x1xi32>
    %19 = tt.splat %arg1 : !tt.ptr<f16> -> tensor<32x1x!tt.ptr<f16>>
    %20 = tt.addptr %19, %18 : tensor<32x1x!tt.ptr<f16>>, tensor<32x1xi32>
    %21 = tt.expand_dims %1 {axis = 0 : i32} : tensor<64xi32> -> tensor<1x64xi32>
    %22 = tt.broadcast %20 : tensor<32x1x!tt.ptr<f16>> -> tensor<32x64x!tt.ptr<f16>>
    %23 = tt.broadcast %21 : tensor<1x64xi32> -> tensor<32x64xi32>
    %24 = tt.addptr %22, %23 : tensor<32x64x!tt.ptr<f16>>, tensor<32x64xi32>
    %25 = tt.splat %arg6 : i32 -> tensor<32x1xi32>
    %26 = arith.cmpi slt, %2, %25 : tensor<32x1xi32>
    %27 = tt.splat %arg5 : i32 -> tensor<1x64xi32>
    %28 = arith.cmpi slt, %21, %27 : tensor<1x64xi32>
    %29 = tt.broadcast %26 : tensor<32x1xi1> -> tensor<32x64xi1>
    %30 = tt.broadcast %28 : tensor<1x64xi1> -> tensor<32x64xi1>
    %31 = arith.andi %29, %30 : tensor<32x64xi1>
    %32 = tt.load %24, %31, %cst : tensor<32x64x!tt.ptr<f16>>
    %33 = tt.dot %17, %32, %cst_1 : tensor<32x32xf16> * tensor<32x64xf16> -> tensor<32x64xf32>
    %34 = tt.splat %arg3 : !tt.ptr<f32> -> tensor<32x1x!tt.ptr<f32>>
    %35 = tt.addptr %34, %18 : tensor<32x1x!tt.ptr<f32>>, tensor<32x1xi32>
    %36 = tt.broadcast %35 : tensor<32x1x!tt.ptr<f32>> -> tensor<32x64x!tt.ptr<f32>>
    %37 = tt.addptr %36, %23 : tensor<32x64x!tt.ptr<f32>>, tensor<32x64xi32>
    %38 = tt.broadcast %11 : tensor<32x1xi1> -> tensor<32x64xi1>
    %39 = arith.andi %38, %30 : tensor<32x64xi1>
    tt.store %37, %33, %39 : tensor<32x64x!tt.ptr<f32>>
    tt.return
  }
}
