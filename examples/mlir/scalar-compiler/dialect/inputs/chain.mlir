func.func @rows(%x: tensor<?x4xf32>) -> index {
  %a = my.add_one %x : tensor<?x4xf32>
  %b = my.add_one %a : tensor<?x4xf32>
  %c0 = arith.constant 0 : index
  %m = tensor.dim %b, %c0 : tensor<?x4xf32>
  return %m : index
}
