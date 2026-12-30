func.func @entry(%v0: tensor<2x3xf32>, %v1: tensor<3x2xf32>, %v2: tensor<2xf32>) -> (tensor<2x2xf32>) {
  %v3 = "mt.matmul"(%v0, %v1) : (tensor<2x3xf32>, tensor<3x2xf32>) -> tensor<2x2xf32> loc("bias_forms.py:16")
  %v4 = "mt.broadcast_in_dim"(%v2) {dims = array<i64: 1>} : (tensor<2xf32>) -> tensor<2x2xf32> loc("bias_forms.py:17")
  %v5 = "mt.add"(%v3, %v4) : (tensor<2x2xf32>, tensor<2x2xf32>) -> tensor<2x2xf32> loc("bias_forms.py:17")
  %v6 = "mt.relu"(%v5) : (tensor<2x2xf32>) -> tensor<2x2xf32> loc("bias_forms.py:17")
  return %v6 : tensor<2x2xf32>
}
