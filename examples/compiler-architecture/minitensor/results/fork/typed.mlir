module {
  func.func @entry(%arg0: tensor<2x2xf32>, %arg1: tensor<2x2xf32>, %arg2: tensor<2xf32>, %arg3: tensor<2x2xf32>, %arg4: tensor<2xf32>) -> (tensor<2x2xf32>, tensor<2x2xf32>) {
    %0 = "mt.matmul"(%arg0, %arg1) : (tensor<2x2xf32>, tensor<2x2xf32>) -> tensor<2x2xf32>
    %1 = "mt.bias_add"(%0, %arg2) : (tensor<2x2xf32>, tensor<2xf32>) -> tensor<2x2xf32>
    %2 = "mt.relu"(%1) : (tensor<2x2xf32>) -> tensor<2x2xf32>
    %3 = "mt.matmul"(%2, %arg3) : (tensor<2x2xf32>, tensor<2x2xf32>) -> tensor<2x2xf32>
    %4 = "mt.bias_add"(%2, %arg4) : (tensor<2x2xf32>, tensor<2xf32>) -> tensor<2x2xf32>
    %5 = "mt.relu"(%4) : (tensor<2x2xf32>) -> tensor<2x2xf32>
    return %3, %5 : tensor<2x2xf32>, tensor<2x2xf32>
  }
}
