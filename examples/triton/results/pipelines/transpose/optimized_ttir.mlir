module {
  tt.func public @copy_tile(%arg0: !tt.ptr<f32> {tt.divisibility = 16 : i32}, %arg1: !tt.ptr<f32> {tt.divisibility = 16 : i32}, %arg2: i32) {
    %cst = arith.constant dense<32> : tensor<32x1xi32>
    %cst_0 = arith.constant dense<32> : tensor<1x32xi32>
    %cst_1 = arith.constant dense<0.000000e+00> : tensor<32x32xf32>
    %0 = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32>
    %1 = tt.expand_dims %0 {axis = 1 : i32} : tensor<32xi32> -> tensor<32x1xi32>
    %2 = tt.expand_dims %0 {axis = 0 : i32} : tensor<32xi32> -> tensor<1x32xi32>
    %3 = tt.broadcast %1 : tensor<32x1xi32> -> tensor<32x32xi32>
    %4 = tt.broadcast %2 : tensor<1x32xi32> -> tensor<32x32xi32>
    %5 = arith.muli %2, %cst_0 : tensor<1x32xi32>
    %6 = tt.broadcast %5 : tensor<1x32xi32> -> tensor<32x32xi32>
    %7 = arith.addi %3, %6 : tensor<32x32xi32>
    %8 = arith.muli %1, %cst : tensor<32x1xi32>
    %9 = tt.broadcast %8 : tensor<32x1xi32> -> tensor<32x32xi32>
    %10 = arith.addi %9, %4 : tensor<32x32xi32>
    %11 = tt.splat %arg0 : !tt.ptr<f32> -> tensor<32x32x!tt.ptr<f32>>
    %12 = tt.splat %arg1 : !tt.ptr<f32> -> tensor<32x32x!tt.ptr<f32>>
    %13 = tt.addptr %11, %7 : tensor<32x32x!tt.ptr<f32>>, tensor<32x32xi32>
    %14 = tt.addptr %12, %10 : tensor<32x32x!tt.ptr<f32>>, tensor<32x32xi32>
    %15 = tt.splat %arg2 : i32 -> tensor<1x32xi32>
    %16 = arith.cmpi slt, %2, %15 : tensor<1x32xi32>
    %17 = tt.broadcast %16 : tensor<1x32xi1> -> tensor<32x32xi1>
    %18 = tt.load %13, %17, %cst_1 : tensor<32x32x!tt.ptr<f32>>
    tt.store %14, %18 : tensor<32x32x!tt.ptr<f32>>
    tt.return
  }
}

