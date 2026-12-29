module {
  func.func @entry(%arg0: tensor<2x3xf32>, %arg1: tensor<3x2xf32>, %arg2: tensor<2xf32>) -> (tensor<2x2xf32>, tensor<2x2xf32>) {
    %0 = "mt.matmul"(%arg0, %arg1) : (tensor<2x3xf32>, tensor<3x2xf32>) -> tensor<2x2xf32>
    %1 = "mt.bias_add"(%0, %arg2) : (tensor<2x2xf32>, tensor<2xf32>) -> tensor<2x2xf32>
    %2 = "mt.relu"(%1) : (tensor<2x2xf32>) -> tensor<2x2xf32>
    return %0, %2 : tensor<2x2xf32>, tensor<2x2xf32>
  }
}
