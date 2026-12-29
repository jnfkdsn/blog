func.func @entry(%x: tensor<2x3xf32>, %w: tensor<3x2xf32>, %b: tensor<2xf32>)
    -> (tensor<2x2xf32>, tensor<2x2xf32>) {
  %c = "mt.matmul"(%x, %w) : (tensor<2x3xf32>, tensor<3x2xf32>) -> tensor<2x2xf32>
  %z = "mt.bias_add"(%c, %b) : (tensor<2x2xf32>, tensor<2xf32>) -> tensor<2x2xf32>
  %y = "mt.relu"(%z) : (tensor<2x2xf32>) -> tensor<2x2xf32>
  return %c, %y : tensor<2x2xf32>, tensor<2x2xf32>
}
