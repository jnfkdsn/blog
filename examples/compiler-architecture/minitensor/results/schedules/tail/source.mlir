func.func @entry(%v0: tensor<2x3xf32>, %v1: tensor<3x7xf32>, %v2: tensor<7xf32>) -> (tensor<2x7xf32>) {
  %v3 = "mt.matmul"(%v0, %v1) : (tensor<2x3xf32>, tensor<3x7xf32>) -> tensor<2x7xf32> loc("schedules.py:21")
  %v4 = "mt.bias_add"(%v3, %v2) : (tensor<2x7xf32>, tensor<7xf32>) -> tensor<2x7xf32> loc("schedules.py:21")
  %v5 = "mt.relu"(%v4) : (tensor<2x7xf32>) -> tensor<2x7xf32> loc("schedules.py:21")
  return %v5 : tensor<2x7xf32>
}
