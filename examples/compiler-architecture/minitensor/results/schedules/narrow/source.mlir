func.func @entry(%v0: tensor<5x3xf32>, %v1: tensor<3x3xf32>, %v2: tensor<3xf32>) -> (tensor<5x3xf32>) {
  %v3 = "mt.matmul"(%v0, %v1) : (tensor<5x3xf32>, tensor<3x3xf32>) -> tensor<5x3xf32> loc("schedules.py:21")
  %v4 = "mt.bias_add"(%v3, %v2) : (tensor<5x3xf32>, tensor<3xf32>) -> tensor<5x3xf32> loc("schedules.py:21")
  %v5 = "mt.relu"(%v4) : (tensor<5x3xf32>) -> tensor<5x3xf32> loc("schedules.py:21")
  return %v5 : tensor<5x3xf32>
}
