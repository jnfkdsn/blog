func.func @entry(%v0: tensor<2x2xf32>) -> (tensor<2x2xf32>, tensor<2x1xf32>) {
  %v1 = "mt.reduce_sum"(%v0) {axis = 1 : i64, keepdims = true} : (tensor<2x2xf32>) -> tensor<2x1xf32> loc("tensors.py:21")
  %v2 = "mt.constant"() {value = dense<0x40000000> : tensor<f32>} : () -> tensor<f32> loc("tensors.py:22")
  %v3 = "mt.broadcast_in_dim"(%v2) {dims = array<i64>} : (tensor<f32>) -> tensor<2x1xf32> loc("tensors.py:22")
  %v4 = "mt.div"(%v1, %v3) : (tensor<2x1xf32>, tensor<2x1xf32>) -> tensor<2x1xf32> loc("tensors.py:22")
  %v5 = "mt.broadcast_in_dim"(%v4) {dims = array<i64: 0, 1>} : (tensor<2x1xf32>) -> tensor<2x2xf32> loc("tensors.py:23")
  %v6 = "mt.sub"(%v0, %v5) : (tensor<2x2xf32>, tensor<2x2xf32>) -> tensor<2x2xf32> loc("tensors.py:23")
  return %v6, %v4 : tensor<2x2xf32>, tensor<2x1xf32>
}
