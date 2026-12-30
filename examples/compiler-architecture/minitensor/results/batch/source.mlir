func.func @entry(%v0: tensor<4x3xf32>, %v1: tensor<2x3xf32>) -> (tensor<4x2xf32>) {
  %v2 = "mt.transpose"(%v1) : (tensor<2x3xf32>) -> tensor<3x2xf32> loc("batch.py:22")
  %v3 = "mt.matmul"(%v0, %v2) : (tensor<4x3xf32>, tensor<3x2xf32>) -> tensor<4x2xf32> loc("batch.py:22")
  return %v3 : tensor<4x2xf32>
}
