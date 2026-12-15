module {
  tt.func public @gather_tiles(%arg0: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %arg1: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %arg2: !tt.ptr<i32> {tt.divisibility = 16 : i32}, %arg3: !tt.ptr<f32> {tt.divisibility = 16 : i32}, %arg4: i32) attributes {noinline = false} {
    %c1_i32 = arith.constant 1 : i32
    %c0_i32 = arith.constant 0 : i32
    %cst = arith.constant dense<32> : tensor<32x1xi32>
    %cst_0 = arith.constant dense<256> : tensor<32x1xi32>
    %c32_i32 = arith.constant 32 : i32
    %cst_1 = arith.constant dense<0.000000e+00> : tensor<32x32xf32>
    %0 = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32>
    %1 = scf.for %arg5 = %c0_i32 to %arg4 step %c1_i32 iter_args(%arg6 = %cst_1) -> (tensor<32x32xf32>)  : i32 {
      %10 = tt.addptr %arg2, %arg5 : !tt.ptr<i32>, i32
      %11 = tt.load %10 : !tt.ptr<i32>
      %12 = arith.muli %11, %c32_i32 : i32
      %13 = tt.splat %12 : i32 -> tensor<32xi32>
      %14 = arith.addi %13, %0 : tensor<32xi32>
      %15 = tt.expand_dims %0 {axis = 1 : i32} : tensor<32xi32> -> tensor<32x1xi32>
      %16 = arith.muli %15, %cst_0 : tensor<32x1xi32>
      %17 = tt.splat %arg0 : !tt.ptr<f16> -> tensor<32x1x!tt.ptr<f16>>
      %18 = tt.addptr %17, %16 : tensor<32x1x!tt.ptr<f16>>, tensor<32x1xi32>
      %19 = tt.expand_dims %14 {axis = 0 : i32} : tensor<32xi32> -> tensor<1x32xi32>
      %20 = tt.broadcast %18 : tensor<32x1x!tt.ptr<f16>> -> tensor<32x32x!tt.ptr<f16>>
      %21 = tt.broadcast %19 : tensor<1x32xi32> -> tensor<32x32xi32>
      %22 = tt.addptr %20, %21 : tensor<32x32x!tt.ptr<f16>>, tensor<32x32xi32>
      %23 = tt.load %22 : tensor<32x32x!tt.ptr<f16>>
      %24 = tt.expand_dims %14 {axis = 1 : i32} : tensor<32xi32> -> tensor<32x1xi32>
      %25 = arith.muli %24, %cst : tensor<32x1xi32>
      %26 = tt.splat %arg1 : !tt.ptr<f16> -> tensor<32x1x!tt.ptr<f16>>
      %27 = tt.addptr %26, %25 : tensor<32x1x!tt.ptr<f16>>, tensor<32x1xi32>
      %28 = tt.expand_dims %0 {axis = 0 : i32} : tensor<32xi32> -> tensor<1x32xi32>
      %29 = tt.broadcast %27 : tensor<32x1x!tt.ptr<f16>> -> tensor<32x32x!tt.ptr<f16>>
      %30 = tt.broadcast %28 : tensor<1x32xi32> -> tensor<32x32xi32>
      %31 = tt.addptr %29, %30 : tensor<32x32x!tt.ptr<f16>>, tensor<32x32xi32>
      %32 = tt.load %31 : tensor<32x32x!tt.ptr<f16>>
      %33 = tt.dot %23, %32, %arg6, inputPrecision = tf32 : tensor<32x32xf16> * tensor<32x32xf16> -> tensor<32x32xf32>
      scf.yield %33 : tensor<32x32xf32>
    }
    %2 = tt.expand_dims %0 {axis = 1 : i32} : tensor<32xi32> -> tensor<32x1xi32>
    %3 = arith.muli %2, %cst : tensor<32x1xi32>
    %4 = tt.splat %arg3 : !tt.ptr<f32> -> tensor<32x1x!tt.ptr<f32>>
    %5 = tt.addptr %4, %3 : tensor<32x1x!tt.ptr<f32>>, tensor<32x1xi32>
    %6 = tt.expand_dims %0 {axis = 0 : i32} : tensor<32xi32> -> tensor<1x32xi32>
    %7 = tt.broadcast %5 : tensor<32x1x!tt.ptr<f32>> -> tensor<32x32x!tt.ptr<f32>>
    %8 = tt.broadcast %6 : tensor<1x32xi32> -> tensor<32x32xi32>
    %9 = tt.addptr %7, %8 : tensor<32x32x!tt.ptr<f32>>, tensor<32x32xi32>
    tt.store %9, %1 : tensor<32x32x!tt.ptr<f32>>
    tt.return
  }
}
