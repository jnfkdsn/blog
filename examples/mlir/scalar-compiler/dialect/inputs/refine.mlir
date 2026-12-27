func.func @specialized(%x: tensor<8x4xf32>) -> tensor<?x4xf32> {
  %y = my.add_one %x : tensor<8x4xf32>
  %r = tensor.cast %y : tensor<8x4xf32> to tensor<?x4xf32>
  return %r : tensor<?x4xf32>
}
