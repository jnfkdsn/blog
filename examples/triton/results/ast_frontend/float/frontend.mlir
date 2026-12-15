module {
  tt.func public @increment(%arg0: !tt.ptr<f32>, %arg1: !tt.ptr<f32>, %arg2: i32) attributes {noinline = false} {
    %0 = tt.make_range {end = 8 : i32, start = 0 : i32} : tensor<8xi32>
    %1 = tt.splat %arg0 : !tt.ptr<f32> -> tensor<8x!tt.ptr<f32>>
    %2 = tt.addptr %1, %0 : tensor<8x!tt.ptr<f32>>, tensor<8xi32>
    %3 = tt.splat %arg2 : i32 -> tensor<8xi32>
    %4 = arith.cmpi slt, %0, %3 : tensor<8xi32>
    %c0_i32 = arith.constant 0 : i32
    %cst = arith.constant dense<0> : tensor<8xi32>
    %5 = arith.sitofp %cst : tensor<8xi32> to tensor<8xf32>
    %6 = tt.load %2, %4, %5 : tensor<8x!tt.ptr<f32>>
    %c1_i32 = arith.constant 1 : i32
    %cst_0 = arith.constant 1.000000e+00 : f32
    %cst_1 = arith.constant dense<1.000000e+00> : tensor<8xf32>
    %7 = arith.addf %6, %cst_1 : tensor<8xf32>
    %8 = tt.splat %arg1 : !tt.ptr<f32> -> tensor<8x!tt.ptr<f32>>
    %9 = tt.addptr %8, %0 : tensor<8x!tt.ptr<f32>>, tensor<8xi32>
    %10 = tt.splat %arg2 : i32 -> tensor<8xi32>
    %11 = arith.cmpi slt, %0, %10 : tensor<8xi32>
    tt.store %9, %7, %11 : tensor<8x!tt.ptr<f32>>
    tt.return
  }
}

