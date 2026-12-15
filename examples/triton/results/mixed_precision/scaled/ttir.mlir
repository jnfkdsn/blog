module {
  tt.func public @scaled(%arg0: !tt.ptr<f8E4M3FN>, %arg1: !tt.ptr<f8E4M3FN>, %arg2: !tt.ptr<i8>, %arg3: !tt.ptr<i8>, %arg4: !tt.ptr<f32>) attributes {noinline = false} {
    %cst = arith.constant dense<16> : tensor<16x1xi32>
    %cst_0 = arith.constant dense<0.000000e+00> : tensor<16x16xf32>
    %cst_1 = arith.constant dense<2> : tensor<16x1xi32>
    %cst_2 = arith.constant dense<16> : tensor<64x1xi32>
    %cst_3 = arith.constant dense<64> : tensor<16x1xi32>
    %0 = tt.make_range {end = 16 : i32, start = 0 : i32} : tensor<16xi32>
    %1 = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32>
    %2 = tt.make_range {end = 2 : i32, start = 0 : i32} : tensor<2xi32>
    %3 = tt.expand_dims %0 {axis = 1 : i32} : tensor<16xi32> -> tensor<16x1xi32>
    %4 = arith.muli %3, %cst_3 : tensor<16x1xi32>
    %5 = tt.splat %arg0 : !tt.ptr<f8E4M3FN> -> tensor<16x1x!tt.ptr<f8E4M3FN>>
    %6 = tt.addptr %5, %4 : tensor<16x1x!tt.ptr<f8E4M3FN>>, tensor<16x1xi32>
    %7 = tt.expand_dims %1 {axis = 0 : i32} : tensor<64xi32> -> tensor<1x64xi32>
    %8 = tt.broadcast %6 : tensor<16x1x!tt.ptr<f8E4M3FN>> -> tensor<16x64x!tt.ptr<f8E4M3FN>>
    %9 = tt.broadcast %7 : tensor<1x64xi32> -> tensor<16x64xi32>
    %10 = tt.addptr %8, %9 : tensor<16x64x!tt.ptr<f8E4M3FN>>, tensor<16x64xi32>
    %11 = tt.load %10 : tensor<16x64x!tt.ptr<f8E4M3FN>>
    %12 = tt.expand_dims %1 {axis = 1 : i32} : tensor<64xi32> -> tensor<64x1xi32>
    %13 = arith.muli %12, %cst_2 : tensor<64x1xi32>
    %14 = tt.splat %arg1 : !tt.ptr<f8E4M3FN> -> tensor<64x1x!tt.ptr<f8E4M3FN>>
    %15 = tt.addptr %14, %13 : tensor<64x1x!tt.ptr<f8E4M3FN>>, tensor<64x1xi32>
    %16 = tt.expand_dims %0 {axis = 0 : i32} : tensor<16xi32> -> tensor<1x16xi32>
    %17 = tt.broadcast %15 : tensor<64x1x!tt.ptr<f8E4M3FN>> -> tensor<64x16x!tt.ptr<f8E4M3FN>>
    %18 = tt.broadcast %16 : tensor<1x16xi32> -> tensor<64x16xi32>
    %19 = tt.addptr %17, %18 : tensor<64x16x!tt.ptr<f8E4M3FN>>, tensor<64x16xi32>
    %20 = tt.load %19 : tensor<64x16x!tt.ptr<f8E4M3FN>>
    %21 = arith.muli %3, %cst_1 : tensor<16x1xi32>
    %22 = tt.splat %arg2 : !tt.ptr<i8> -> tensor<16x1x!tt.ptr<i8>>
    %23 = tt.addptr %22, %21 : tensor<16x1x!tt.ptr<i8>>, tensor<16x1xi32>
    %24 = tt.expand_dims %2 {axis = 0 : i32} : tensor<2xi32> -> tensor<1x2xi32>
    %25 = tt.broadcast %23 : tensor<16x1x!tt.ptr<i8>> -> tensor<16x2x!tt.ptr<i8>>
    %26 = tt.broadcast %24 : tensor<1x2xi32> -> tensor<16x2xi32>
    %27 = tt.addptr %25, %26 : tensor<16x2x!tt.ptr<i8>>, tensor<16x2xi32>
    %28 = tt.load %27 : tensor<16x2x!tt.ptr<i8>>
    %29 = tt.splat %arg3 : !tt.ptr<i8> -> tensor<16x1x!tt.ptr<i8>>
    %30 = tt.addptr %29, %21 : tensor<16x1x!tt.ptr<i8>>, tensor<16x1xi32>
    %31 = tt.broadcast %30 : tensor<16x1x!tt.ptr<i8>> -> tensor<16x2x!tt.ptr<i8>>
    %32 = tt.addptr %31, %26 : tensor<16x2x!tt.ptr<i8>>, tensor<16x2xi32>
    %33 = tt.load %32 : tensor<16x2x!tt.ptr<i8>>
    %34 = tt.dot_scaled %11 scale %28, %20 scale %33, %cst_0 lhs = e4m3 rhs = e4m3 {fastMath = false} : tensor<16x64xf8E4M3FN>, tensor<16x2xi8> * tensor<64x16xf8E4M3FN>, tensor<16x2xi8> -> tensor<16x16xf32>
    %35 = arith.muli %3, %cst : tensor<16x1xi32>
    %36 = tt.splat %arg4 : !tt.ptr<f32> -> tensor<16x1x!tt.ptr<f32>>
    %37 = tt.addptr %36, %35 : tensor<16x1x!tt.ptr<f32>>, tensor<16x1xi32>
    %38 = tt.broadcast %37 : tensor<16x1x!tt.ptr<f32>> -> tensor<16x16x!tt.ptr<f32>>
    %39 = tt.broadcast %16 : tensor<1x16xi32> -> tensor<16x16xi32>
    %40 = tt.addptr %38, %39 : tensor<16x16x!tt.ptr<f32>>, tensor<16x16xi32>
    tt.store %40, %34 : tensor<16x16x!tt.ptr<f32>>
    tt.return
  }
}
