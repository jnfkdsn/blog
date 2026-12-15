module {
  tt.func public @unary(%arg0: !tt.ptr<f32>, %arg1: !tt.ptr<f32>, %arg2: i32) attributes {noinline = false} {
    %cst = arith.constant dense<0.000000e+00> : tensor<128xf32>
    %cst_0 = arith.constant dense<1.000000e+00> : tensor<128xf32>
    %0 = tt.make_range {end = 128 : i32, start = 0 : i32} : tensor<128xi32>
    %1 = tt.splat %arg0 : !tt.ptr<f32> -> tensor<128x!tt.ptr<f32>>
    %2 = tt.addptr %1, %0 : tensor<128x!tt.ptr<f32>>, tensor<128xi32>
    %3 = tt.splat %arg2 : i32 -> tensor<128xi32>
    %4 = arith.cmpi slt, %0, %3 : tensor<128xi32>
    %5 = tt.load %2, %4, %cst : tensor<128x!tt.ptr<f32>>
    %6 = math.exp %5 : tensor<128xf32>
    %7 = arith.subf %6, %cst_0 : tensor<128xf32>
    %8 = tt.splat %arg1 : !tt.ptr<f32> -> tensor<128x!tt.ptr<f32>>
    %9 = tt.addptr %8, %0 : tensor<128x!tt.ptr<f32>>, tensor<128xi32>
    tt.store %9, %7, %4 : tensor<128x!tt.ptr<f32>>
    tt.return
  }
}
