module {
  tt.func public @tiles(%arg0: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %arg1: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %arg2: !tt.ptr<f32> {tt.divisibility = 16 : i32}, %arg3: i32) attributes {noinline = false} {
    %c1_i32 = arith.constant 1 : i32
    %c0_i32 = arith.constant 0 : i32
    %cst = arith.constant dense<32> : tensor<32x1xi32>
    %cst_0 = arith.constant dense<256> : tensor<32x1xi32>
    %c32_i32 = arith.constant 32 : i32
    %cst_1 = arith.constant dense<0.000000e+00> : tensor<32x32xf32>
    %0 = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32>
    %1 = scf.for %arg4 = %c0_i32 to %arg3 step %c1_i32 iter_args(%arg5 = %cst_1) -> (tensor<32x32xf32>)  : i32 {
      %10 = arith.muli %arg4, %c32_i32 : i32
      %11 = tt.splat %10 : i32 -> tensor<32xi32>
      %12 = arith.addi %11, %0 : tensor<32xi32>
      %13 = tt.expand_dims %0 {axis = 1 : i32} : tensor<32xi32> -> tensor<32x1xi32>
      %14 = arith.muli %13, %cst_0 : tensor<32x1xi32>
      %15 = tt.splat %arg0 : !tt.ptr<f16> -> tensor<32x1x!tt.ptr<f16>>
      %16 = tt.addptr %15, %14 : tensor<32x1x!tt.ptr<f16>>, tensor<32x1xi32>
      %17 = tt.expand_dims %12 {axis = 0 : i32} : tensor<32xi32> -> tensor<1x32xi32>
      %18 = tt.broadcast %16 : tensor<32x1x!tt.ptr<f16>> -> tensor<32x32x!tt.ptr<f16>>
      %19 = tt.broadcast %17 : tensor<1x32xi32> -> tensor<32x32xi32>
      %20 = tt.addptr %18, %19 : tensor<32x32x!tt.ptr<f16>>, tensor<32x32xi32>
      %21 = tt.load %20 : tensor<32x32x!tt.ptr<f16>>
      %22 = tt.expand_dims %12 {axis = 1 : i32} : tensor<32xi32> -> tensor<32x1xi32>
      %23 = arith.muli %22, %cst : tensor<32x1xi32>
      %24 = tt.splat %arg1 : !tt.ptr<f16> -> tensor<32x1x!tt.ptr<f16>>
      %25 = tt.addptr %24, %23 : tensor<32x1x!tt.ptr<f16>>, tensor<32x1xi32>
      %26 = tt.expand_dims %0 {axis = 0 : i32} : tensor<32xi32> -> tensor<1x32xi32>
      %27 = tt.broadcast %25 : tensor<32x1x!tt.ptr<f16>> -> tensor<32x32x!tt.ptr<f16>>
      %28 = tt.broadcast %26 : tensor<1x32xi32> -> tensor<32x32xi32>
      %29 = tt.addptr %27, %28 : tensor<32x32x!tt.ptr<f16>>, tensor<32x32xi32>
      %30 = tt.load %29 : tensor<32x32x!tt.ptr<f16>>
      %31 = tt.dot %21, %30, %arg5, inputPrecision = tf32 : tensor<32x32xf16> * tensor<32x32xf16> -> tensor<32x32xf32>
      scf.yield %31 : tensor<32x32xf32>
    }
    %2 = tt.expand_dims %0 {axis = 1 : i32} : tensor<32xi32> -> tensor<32x1xi32>
    %3 = arith.muli %2, %cst : tensor<32x1xi32>
    %4 = tt.splat %arg2 : !tt.ptr<f32> -> tensor<32x1x!tt.ptr<f32>>
    %5 = tt.addptr %4, %3 : tensor<32x1x!tt.ptr<f32>>, tensor<32x1xi32>
    %6 = tt.expand_dims %0 {axis = 0 : i32} : tensor<32xi32> -> tensor<1x32xi32>
    %7 = tt.broadcast %5 : tensor<32x1x!tt.ptr<f32>> -> tensor<32x32x!tt.ptr<f32>>
    %8 = tt.broadcast %6 : tensor<1x32xi32> -> tensor<32x32xi32>
    %9 = tt.addptr %7, %8 : tensor<32x32x!tt.ptr<f32>>, tensor<32x32xi32>
    tt.store %9, %1 : tensor<32x32x!tt.ptr<f32>>
    tt.return
  }
}
