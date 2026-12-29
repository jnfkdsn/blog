func.func @entry(%v0: tensor<2x2xf32>, %v1: tensor<2x2xf32>, %v2: tensor<2xf32>, %v3: tensor<2x2xf32>, %v4: tensor<2xf32>) -> (tensor<2x2xf32>, tensor<2x2xf32>, tensor<2x2xf32>) {
  %v5 = "mt.matmul"(%v0, %v1) : (tensor<2x2xf32>, tensor<2x2xf32>) -> tensor<2x2xf32> loc("tensors.py:13")
  %v6 = "mt.bias_add"(%v5, %v2) : (tensor<2x2xf32>, tensor<2xf32>) -> tensor<2x2xf32> loc("tensors.py:13")
  %v7 = "mt.relu"(%v6) : (tensor<2x2xf32>) -> tensor<2x2xf32> loc("tensors.py:13")
  %v8 = "mt.matmul"(%v7, %v3) : (tensor<2x2xf32>, tensor<2x2xf32>) -> tensor<2x2xf32> loc("tensors.py:14")
  %v9 = "mt.broadcast_in_dim"(%v4) {dims = array<i64: 1>} : (tensor<2xf32>) -> tensor<2x2xf32> loc("tensors.py:15")
  %v10 = "mt.add"(%v7, %v9) : (tensor<2x2xf32>, tensor<2x2xf32>) -> tensor<2x2xf32> loc("tensors.py:15")
  %v11 = "mt.relu"(%v10) : (tensor<2x2xf32>) -> tensor<2x2xf32> loc("tensors.py:15")
  %v12 = "mt.add"(%v8, %v11) : (tensor<2x2xf32>, tensor<2x2xf32>) -> tensor<2x2xf32> loc("tensors.py:16")
  return %v8, %v11, %v12 : tensor<2x2xf32>, tensor<2x2xf32>, tensor<2x2xf32>
}
