module {
  tt.func public @increment(%arg0: !tt.ptr<f32>, %arg1: !tt.ptr<f32>, %arg2: i32) attributes {noinline = false} {
    %cst = arith.constant dense<0.000000e+00> : tensor<8xf32>
    %cst_0 = arith.constant dense<1.000000e+00> : tensor<8xf32>
    %0 = tt.make_range {end = 8 : i32, start = 0 : i32} : tensor<8xi32>
    %1 = tt.splat %arg0 : !tt.ptr<f32> -> tensor<8x!tt.ptr<f32>>
    %2 = tt.addptr %1, %0 : tensor<8x!tt.ptr<f32>>, tensor<8xi32>
    %3 = tt.splat %arg2 : i32 -> tensor<8xi32>
    %4 = arith.cmpi slt, %0, %3 : tensor<8xi32>
    %5 = tt.load %2, %4, %cst : tensor<8x!tt.ptr<f32>>
    %6 = arith.addf %5, %cst_0 : tensor<8xf32>
    %7 = tt.splat %arg1 : !tt.ptr<f32> -> tensor<8x!tt.ptr<f32>>
    %8 = tt.addptr %7, %0 : tensor<8x!tt.ptr<f32>>, tensor<8xi32>
    tt.store %8, %6, %4 : tensor<8x!tt.ptr<f32>>
    tt.return
  }
}

