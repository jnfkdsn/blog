func.func @entry(%v0: tensor<2x3xf32>) -> (tensor<3x2xf32>, tensor<6xf32>, tensor<6xf32>) {
  %v1 = "mt.transpose"(%v0) : (tensor<2x3xf32>) -> tensor<3x2xf32> loc("tensors.py:28")
  %v2 = "mt.reshape"(%v1) : (tensor<3x2xf32>) -> tensor<6xf32> loc("tensors.py:29")
  %v3 = "mt.reshape"(%v0) : (tensor<2x3xf32>) -> tensor<6xf32> loc("tensors.py:29")
  return %v1, %v2, %v3 : tensor<3x2xf32>, tensor<6xf32>, tensor<6xf32>
}
