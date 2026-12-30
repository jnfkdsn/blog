func.func @entry(%v0: tensor<2x5xf32>, %v1: tensor<5xf32>) -> (tensor<2x5xf32>, tensor<2x1xf32>) {
  %v2 = "mt.mul"(%v0, %v0) : (tensor<2x5xf32>, tensor<2x5xf32>) -> tensor<2x5xf32> loc("evolution.py:15")
  %v3 = "mt.reduce_sum"(%v2) {axis = 1 : i64, keepdims = true} : (tensor<2x5xf32>) -> tensor<2x1xf32> loc("evolution.py:15")
  %v4 = "mt.constant"() {value = dense<0x40A00000> : tensor<f32>} : () -> tensor<f32> loc("evolution.py:15")
  %v5 = "mt.broadcast_in_dim"(%v4) {dims = array<i64>} : (tensor<f32>) -> tensor<2x1xf32> loc("evolution.py:15")
  %v6 = "mt.div"(%v3, %v5) : (tensor<2x1xf32>, tensor<2x1xf32>) -> tensor<2x1xf32> loc("evolution.py:15")
  %v7 = "mt.constant"() {value = dense<0x3727C5AC> : tensor<f32>} : () -> tensor<f32> loc("evolution.py:16")
  %v8 = "mt.broadcast_in_dim"(%v7) {dims = array<i64>} : (tensor<f32>) -> tensor<2x1xf32> loc("evolution.py:16")
  %v9 = "mt.add"(%v6, %v8) : (tensor<2x1xf32>, tensor<2x1xf32>) -> tensor<2x1xf32> loc("evolution.py:16")
  %v10 = "mt.rsqrt"(%v9) : (tensor<2x1xf32>) -> tensor<2x1xf32> loc("evolution.py:16")
  %v11 = "mt.broadcast_in_dim"(%v10) {dims = array<i64: 0, 1>} : (tensor<2x1xf32>) -> tensor<2x5xf32> loc("evolution.py:17")
  %v12 = "mt.mul"(%v0, %v11) : (tensor<2x5xf32>, tensor<2x5xf32>) -> tensor<2x5xf32> loc("evolution.py:17")
  %v13 = "mt.broadcast_in_dim"(%v1) {dims = array<i64: 1>} : (tensor<5xf32>) -> tensor<2x5xf32> loc("evolution.py:17")
  %v14 = "mt.mul"(%v12, %v13) : (tensor<2x5xf32>, tensor<2x5xf32>) -> tensor<2x5xf32> loc("evolution.py:17")
  return %v14, %v10 : tensor<2x5xf32>, tensor<2x1xf32>
}
