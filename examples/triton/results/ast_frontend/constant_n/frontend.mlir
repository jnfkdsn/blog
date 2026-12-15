module {
  tt.func public @increment(%arg0: !tt.ptr<f32>, %arg1: !tt.ptr<f32>) attributes {noinline = false} {
    %0 = tt.make_range {end = 8 : i32, start = 0 : i32} : tensor<8xi32>
    %1 = tt.splat %arg0 : !tt.ptr<f32> -> tensor<8x!tt.ptr<f32>>
    %2 = tt.addptr %1, %0 : tensor<8x!tt.ptr<f32>>, tensor<8xi32>
    %c3_i32 = arith.constant 3 : i32
    %cst = arith.constant dense<3> : tensor<8xi32>
    %3 = arith.cmpi slt, %0, %cst : tensor<8xi32>
    %c0_i32 = arith.constant 0 : i32
    %cst_0 = arith.constant dense<0> : tensor<8xi32>
    %4 = arith.sitofp %cst_0 : tensor<8xi32> to tensor<8xf32>
    %5 = tt.load %2, %3, %4 : tensor<8x!tt.ptr<f32>>
    %c1_i32 = arith.constant 1 : i32
    %cst_1 = arith.constant 1.000000e+00 : f32
    %cst_2 = arith.constant dense<1.000000e+00> : tensor<8xf32>
    %6 = arith.addf %5, %cst_2 : tensor<8xf32>
    %7 = tt.splat %arg1 : !tt.ptr<f32> -> tensor<8x!tt.ptr<f32>>
    %8 = tt.addptr %7, %0 : tensor<8x!tt.ptr<f32>>, tensor<8xi32>
    %c3_i32_3 = arith.constant 3 : i32
    %cst_4 = arith.constant dense<3> : tensor<8xi32>
    %9 = arith.cmpi slt, %0, %cst_4 : tensor<8xi32>
    tt.store %8, %6, %9 : tensor<8x!tt.ptr<f32>>
    tt.return
  }
}

