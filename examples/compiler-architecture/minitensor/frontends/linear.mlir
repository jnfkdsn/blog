func.func @entry(%v0: tensor<2x3xf32>, %v1: tensor<3x2xf32>, %v2: tensor<2xf32>) -> (tensor<2x2xf32>) {
  %v3 = "mt.matmul"(%v0, %v1) : (tensor<2x3xf32>, tensor<3x2xf32>) -> tensor<2x2xf32> loc("linear / aten.linear.default")
  %v4 = "mt.bias_add"(%v3, %v2) : (tensor<2x2xf32>, tensor<2xf32>) -> tensor<2x2xf32> loc("linear / aten.linear.default")
  %v5 = "mt.relu"(%v4) : (tensor<2x2xf32>) -> tensor<2x2xf32> loc("relu / aten.relu.default")
  return %v5 : tensor<2x2xf32>
}
