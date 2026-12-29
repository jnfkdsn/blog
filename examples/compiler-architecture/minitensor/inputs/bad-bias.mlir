func.func @entry(%x: tensor<2x3xf32>, %b: tensor<1xf32>) -> tensor<2x3xf32> {
  %y = "mt.bias_add"(%x, %b) : (tensor<2x3xf32>, tensor<1xf32>) -> tensor<2x3xf32>
  return %y : tensor<2x3xf32>
}
