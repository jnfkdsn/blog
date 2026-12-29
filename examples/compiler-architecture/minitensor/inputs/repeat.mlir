func.func @entry(%x: tensor<1x4xf32>, %v: tensor<4xf32>)
    -> (tensor<4xf32>, tensor<1x4xf32>, tensor<1x4xf32>, tensor<1x4xf32>) {
  %y = "mt.relu"(%x) : (tensor<1x4xf32>) -> tensor<1x4xf32>
  return %v, %y, %x, %y : tensor<4xf32>, tensor<1x4xf32>, tensor<1x4xf32>, tensor<1x4xf32>
}
