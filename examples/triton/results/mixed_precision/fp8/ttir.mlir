module {
  tt.func public @dot(%arg0: !tt.ptr<f8E4M3FN>, %arg1: !tt.ptr<f8E4M3FN>, %arg2: !tt.ptr<f32>) attributes {noinline = false} {
    %cst = arith.constant dense<16> : tensor<16x1xi32>
    %cst_0 = arith.constant dense<0.000000e+00> : tensor<16x16xf32>
    %cst_1 = arith.constant dense<16> : tensor<32x1xi32>
    %cst_2 = arith.constant dense<32> : tensor<16x1xi32>
    %0 = tt.make_range {end = 16 : i32, start = 0 : i32} : tensor<16xi32>
    %1 = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32>
    %2 = tt.expand_dims %0 {axis = 1 : i32} : tensor<16xi32> -> tensor<16x1xi32>
    %3 = arith.muli %2, %cst_2 : tensor<16x1xi32>
    %4 = tt.splat %arg0 : !tt.ptr<f8E4M3FN> -> tensor<16x1x!tt.ptr<f8E4M3FN>>
    %5 = tt.addptr %4, %3 : tensor<16x1x!tt.ptr<f8E4M3FN>>, tensor<16x1xi32>
    %6 = tt.expand_dims %1 {axis = 0 : i32} : tensor<32xi32> -> tensor<1x32xi32>
    %7 = tt.broadcast %5 : tensor<16x1x!tt.ptr<f8E4M3FN>> -> tensor<16x32x!tt.ptr<f8E4M3FN>>
    %8 = tt.broadcast %6 : tensor<1x32xi32> -> tensor<16x32xi32>
    %9 = tt.addptr %7, %8 : tensor<16x32x!tt.ptr<f8E4M3FN>>, tensor<16x32xi32>
    %10 = tt.load %9 : tensor<16x32x!tt.ptr<f8E4M3FN>>
    %11 = tt.expand_dims %1 {axis = 1 : i32} : tensor<32xi32> -> tensor<32x1xi32>
    %12 = arith.muli %11, %cst_1 : tensor<32x1xi32>
    %13 = tt.splat %arg1 : !tt.ptr<f8E4M3FN> -> tensor<32x1x!tt.ptr<f8E4M3FN>>
    %14 = tt.addptr %13, %12 : tensor<32x1x!tt.ptr<f8E4M3FN>>, tensor<32x1xi32>
    %15 = tt.expand_dims %0 {axis = 0 : i32} : tensor<16xi32> -> tensor<1x16xi32>
    %16 = tt.broadcast %14 : tensor<32x1x!tt.ptr<f8E4M3FN>> -> tensor<32x16x!tt.ptr<f8E4M3FN>>
    %17 = tt.broadcast %15 : tensor<1x16xi32> -> tensor<32x16xi32>
    %18 = tt.addptr %16, %17 : tensor<32x16x!tt.ptr<f8E4M3FN>>, tensor<32x16xi32>
    %19 = tt.load %18 : tensor<32x16x!tt.ptr<f8E4M3FN>>
    %20 = tt.dot %10, %19, %cst_0 : tensor<16x32xf8E4M3FN> * tensor<32x16xf8E4M3FN> -> tensor<16x16xf32>
    %21 = arith.muli %2, %cst : tensor<16x1xi32>
    %22 = tt.splat %arg2 : !tt.ptr<f32> -> tensor<16x1x!tt.ptr<f32>>
    %23 = tt.addptr %22, %21 : tensor<16x1x!tt.ptr<f32>>, tensor<16x1xi32>
    %24 = tt.broadcast %23 : tensor<16x1x!tt.ptr<f32>> -> tensor<16x16x!tt.ptr<f32>>
    %25 = tt.broadcast %15 : tensor<1x16xi32> -> tensor<16x16xi32>
    %26 = tt.addptr %24, %25 : tensor<16x16x!tt.ptr<f32>>, tensor<16x16xi32>
    tt.store %26, %20 : tensor<16x16x!tt.ptr<f32>>
    tt.return
  }
}
