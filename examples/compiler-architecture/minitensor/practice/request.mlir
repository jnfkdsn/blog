func.func @entry(%x: tensor<2x2xf32>, %w: tensor<2x2xf32>, %b: tensor<2xf32>)
    -> (tensor<2x2xf32>, tensor<2x2xf32>) {
  %a = "mt.relu"(%x) : (tensor<2x2xf32>) -> tensor<2x2xf32>
  %b0 = "mt.matmul"(%a, %w) : (tensor<2x2xf32>, tensor<2x2xf32>) -> tensor<2x2xf32>
  %u = "mt.bias_add"(%b0, %b) : (tensor<2x2xf32>, tensor<2xf32>) -> tensor<2x2xf32>
  %v = "mt.relu"(%b0) : (tensor<2x2xf32>) -> tensor<2x2xf32>
  return %v, %u : tensor<2x2xf32>, tensor<2x2xf32>
}
