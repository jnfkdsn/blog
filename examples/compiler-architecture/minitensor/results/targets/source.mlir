func.func @entry(%v0: tensor<2x3xf32>, %v1: tensor<3x5xf32>, %v2: tensor<5xf32>) -> (tensor<2x5xf32>, tensor<2x5xf32>) {
  %v3 = "mt.matmul"(%v0, %v1) : (tensor<2x3xf32>, tensor<3x5xf32>) -> tensor<2x5xf32> loc("test_targets.py:13")
  %v4 = "mt.bias_add"(%v3, %v2) : (tensor<2x5xf32>, tensor<5xf32>) -> tensor<2x5xf32> loc("test_targets.py:14")
  %v5 = "mt.relu"(%v4) : (tensor<2x5xf32>) -> tensor<2x5xf32> loc("test_targets.py:14")
  return %v3, %v5 : tensor<2x5xf32>, tensor<2x5xf32>
}
