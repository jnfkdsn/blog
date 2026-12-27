func.func @shape0(%x: tensor<?x4xf32>) -> tensor<?x4xf32> {
  %y = my.add_one %x : tensor<?x4xf32>
  return %y : tensor<?x4xf32>
}
func.func @shape1(%x: tensor<0x4xf32>) -> tensor<0x4xf32> {
  %y = my.add_one %x : tensor<0x4xf32>
  return %y : tensor<0x4xf32>
}
func.func @shape2(%x: tensor<?x?xf32>) -> tensor<?x?xf32> {
  %y = my.add_one %x : tensor<?x?xf32>
  return %y : tensor<?x?xf32>
}

func.func @rows(%x: tensor<?x4xf32>) -> index {
  %y = my.add_one %x : tensor<?x4xf32>
  %c0 = arith.constant 0 : index
  %m = tensor.dim %y, %c0 : tensor<?x4xf32>
  return %m : index
}
