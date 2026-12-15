module {
  tt.func @same_mask(%arg0: tensor<8x!tt.ptr<f32>>, %arg1: i1) -> tensor<8xf32> {
    %0 = tt.splat %arg1 : i1 -> tensor<8xi1>
    %cst = arith.constant dense<0.000000e+00> : tensor<8xf32>
    %cst_0 = arith.constant dense<1.000000e+00> : tensor<8xf32>
    %1 = tt.load %arg0, %0, %cst : tensor<8x!tt.ptr<f32>>
    %2 = arith.select %arg1, %1, %cst_0 : tensor<8xf32>
    tt.return %2 : tensor<8xf32>
  }
  tt.func @different_mask(%arg0: tensor<8x!tt.ptr<f32>>, %arg1: i1, %arg2: i1) -> tensor<8xf32> {
    %0 = tt.splat %arg1 : i1 -> tensor<8xi1>
    %cst = arith.constant dense<0.000000e+00> : tensor<8xf32>
    %cst_0 = arith.constant dense<1.000000e+00> : tensor<8xf32>
    %1 = tt.load %arg0, %0, %cst : tensor<8x!tt.ptr<f32>>
    %2 = arith.select %arg2, %1, %cst_0 : tensor<8xf32>
    tt.return %2 : tensor<8xf32>
  }
}

