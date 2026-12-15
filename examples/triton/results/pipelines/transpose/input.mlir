module {
  tt.func public @copy_tile(%arg0: !tt.ptr<f32> {tt.divisibility = 16 : i32}, %arg1: !tt.ptr<f32> {tt.divisibility = 16 : i32}, %arg2: i32) {
    %0 = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32>
    %1 = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32>
    %2 = tt.expand_dims %0 {axis = 1 : i32} : tensor<32xi32> -> tensor<32x1xi32>
    %3 = tt.expand_dims %1 {axis = 0 : i32} : tensor<32xi32> -> tensor<1x32xi32>
    %4 = tt.broadcast %2 : tensor<32x1xi32> -> tensor<32x32xi32>
    %5 = tt.broadcast %3 : tensor<1x32xi32> -> tensor<32x32xi32>
    %cst = arith.constant dense<32> : tensor<32x32xi32>
    %6 = arith.muli %5, %cst : tensor<32x32xi32>
    %7 = arith.addi %4, %6 : tensor<32x32xi32>
    %8 = arith.muli %4, %cst : tensor<32x32xi32>
    %9 = arith.addi %8, %5 : tensor<32x32xi32>
    %10 = tt.splat %arg0 : !tt.ptr<f32> -> tensor<32x32x!tt.ptr<f32>>
    %11 = tt.splat %arg1 : !tt.ptr<f32> -> tensor<32x32x!tt.ptr<f32>>
    %12 = tt.addptr %10, %7 : tensor<32x32x!tt.ptr<f32>>, tensor<32x32xi32>
    %13 = tt.addptr %11, %9 : tensor<32x32x!tt.ptr<f32>>, tensor<32x32xi32>
    %14 = tt.splat %arg2 : i32 -> tensor<32x32xi32>
    %15 = arith.cmpi slt, %5, %14 : tensor<32x32xi32>
    %cst_0 = arith.constant dense<0.000000e+00> : tensor<32x32xf32>
    %16 = tt.load %12, %15, %cst_0 : tensor<32x32x!tt.ptr<f32>>
    tt.store %13, %16 : tensor<32x32x!tt.ptr<f32>>
    tt.return
  }
}

