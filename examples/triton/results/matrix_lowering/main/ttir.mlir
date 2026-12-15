module {
  tt.func public @matmul(%arg0: !tt.ptr<f16>, %arg1: !tt.ptr<f16>, %arg2: !tt.ptr<f32>, %arg3: !tt.ptr<f32>, %arg4: i32, %arg5: i32, %arg6: i32) attributes {noinline = false} {
    %cst = arith.constant dense<0.000000e+00> : tensor<32x32xf16>
    %cst_0 = arith.constant dense<0.000000e+00> : tensor<32x32xf32>
    %cst_1 = arith.constant dense<32> : tensor<32x1xi32>
    %0 = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32>
    %1 = tt.expand_dims %0 {axis = 1 : i32} : tensor<32xi32> -> tensor<32x1xi32>
    %2 = arith.muli %1, %cst_1 : tensor<32x1xi32>
    %3 = tt.splat %arg0 : !tt.ptr<f16> -> tensor<32x1x!tt.ptr<f16>>
    %4 = tt.addptr %3, %2 : tensor<32x1x!tt.ptr<f16>>, tensor<32x1xi32>
    %5 = tt.expand_dims %0 {axis = 0 : i32} : tensor<32xi32> -> tensor<1x32xi32>
    %6 = tt.broadcast %4 : tensor<32x1x!tt.ptr<f16>> -> tensor<32x32x!tt.ptr<f16>>
    %7 = tt.broadcast %5 : tensor<1x32xi32> -> tensor<32x32xi32>
    %8 = tt.addptr %6, %7 : tensor<32x32x!tt.ptr<f16>>, tensor<32x32xi32>
    %9 = tt.splat %arg4 : i32 -> tensor<32x1xi32>
    %10 = arith.cmpi slt, %1, %9 : tensor<32x1xi32>
    %11 = tt.splat %arg6 : i32 -> tensor<1x32xi32>
    %12 = arith.cmpi slt, %5, %11 : tensor<1x32xi32>
    %13 = tt.broadcast %10 : tensor<32x1xi1> -> tensor<32x32xi1>
    %14 = tt.broadcast %12 : tensor<1x32xi1> -> tensor<32x32xi1>
    %15 = arith.andi %13, %14 : tensor<32x32xi1>
    %16 = tt.load %8, %15, %cst : tensor<32x32x!tt.ptr<f16>>
    %17 = tt.splat %arg1 : !tt.ptr<f16> -> tensor<32x1x!tt.ptr<f16>>
    %18 = tt.addptr %17, %2 : tensor<32x1x!tt.ptr<f16>>, tensor<32x1xi32>
    %19 = tt.broadcast %18 : tensor<32x1x!tt.ptr<f16>> -> tensor<32x32x!tt.ptr<f16>>
    %20 = tt.addptr %19, %7 : tensor<32x32x!tt.ptr<f16>>, tensor<32x32xi32>
    %21 = tt.splat %arg6 : i32 -> tensor<32x1xi32>
    %22 = arith.cmpi slt, %1, %21 : tensor<32x1xi32>
    %23 = tt.splat %arg5 : i32 -> tensor<1x32xi32>
    %24 = arith.cmpi slt, %5, %23 : tensor<1x32xi32>
    %25 = tt.broadcast %22 : tensor<32x1xi1> -> tensor<32x32xi1>
    %26 = tt.broadcast %24 : tensor<1x32xi1> -> tensor<32x32xi1>
    %27 = arith.andi %25, %26 : tensor<32x32xi1>
    %28 = tt.load %20, %27, %cst : tensor<32x32x!tt.ptr<f16>>
    %29 = tt.dot %16, %28, %cst_0 : tensor<32x32xf16> * tensor<32x32xf16> -> tensor<32x32xf32>
    %30 = tt.splat %arg3 : !tt.ptr<f32> -> tensor<32x1x!tt.ptr<f32>>
    %31 = tt.addptr %30, %2 : tensor<32x1x!tt.ptr<f32>>, tensor<32x1xi32>
    %32 = tt.broadcast %31 : tensor<32x1x!tt.ptr<f32>> -> tensor<32x32x!tt.ptr<f32>>
    %33 = tt.addptr %32, %7 : tensor<32x32x!tt.ptr<f32>>, tensor<32x32xi32>
    %34 = arith.andi %13, %26 : tensor<32x32xi1>
    tt.store %33, %29, %34 : tensor<32x32x!tt.ptr<f32>>
    tt.return
  }
}
