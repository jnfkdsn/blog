module {
  tt.func public @copy_tile(%arg0: !tt.ptr<f32> {tt.divisibility = 16 : i32}, %arg1: !tt.ptr<f32> {tt.divisibility = 16 : i32}, %arg2: i32) {
    %cst = arith.constant dense<32> : tensor<32x1xi32>
    %cst_0 = arith.constant dense<0.000000e+00> : tensor<32x32xf32>
    %0 = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32>
    %1 = tt.expand_dims %0 {axis = 1 : i32} : tensor<32xi32> -> tensor<32x1xi32>
    %2 = tt.expand_dims %0 {axis = 0 : i32} : tensor<32xi32> -> tensor<1x32xi32>
    %3 = tt.broadcast %2 : tensor<1x32xi32> -> tensor<32x32xi32>
    %4 = arith.muli %1, %cst : tensor<32x1xi32>
    %5 = tt.broadcast %4 : tensor<32x1xi32> -> tensor<32x32xi32>
    %6 = arith.addi %3, %5 : tensor<32x32xi32>
    %7 = tt.splat %arg0 : !tt.ptr<f32> -> tensor<32x32x!tt.ptr<f32>>
    %8 = tt.splat %arg1 : !tt.ptr<f32> -> tensor<32x32x!tt.ptr<f32>>
    %9 = tt.addptr %7, %6 : tensor<32x32x!tt.ptr<f32>>, tensor<32x32xi32>
    %10 = tt.addptr %8, %6 : tensor<32x32x!tt.ptr<f32>>, tensor<32x32xi32>
    %11 = tt.splat %arg2 : i32 -> tensor<1x32xi32>
    %12 = arith.cmpi slt, %2, %11 : tensor<1x32xi32>
    %13 = tt.broadcast %12 : tensor<1x32xi1> -> tensor<32x32xi1>
    %14 = tt.load %9, %13, %cst_0 : tensor<32x32x!tt.ptr<f32>>
    tt.store %10, %14 : tensor<32x32x!tt.ptr<f32>>
    tt.return
  }
}

