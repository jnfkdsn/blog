func.func @restore(%x: tensor<?x?x3xi32>) -> tensor<?x?x3xi32> {
  %zero = arith.constant 0 : index
  %one = arith.constant 1 : index
  %m = tensor.dim %x, %zero : tensor<?x?x3xi32>
  %n = tensor.dim %x, %one : tensor<?x?x3xi32>
  %flat = tensor.collapse_shape %x [[0, 1], [2]]
      : tensor<?x?x3xi32> into tensor<?x3xi32>
  %out = tensor.expand_shape %flat [[0, 1], [2]] output_shape [%m, %n, 3]
      : tensor<?x3xi32> into tensor<?x?x3xi32>
  return %out : tensor<?x?x3xi32>
}
