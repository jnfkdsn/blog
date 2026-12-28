func.func @four_to_seven(%source: tensor<4x0xi32>) -> index {
  %x = tensor.cast %source : tensor<4x0xi32> to tensor<?x0xi32>
  %z = arith.constant 0 : index
  %n = arith.constant 7 : index
  %flat = tensor.collapse_shape %x [[0, 1]]
      : tensor<?x0xi32> into tensor<?xi32>
  %out = tensor.expand_shape %flat [[0, 1]] output_shape [%n, 0]
      : tensor<?xi32> into tensor<?x0xi32>
  %m = tensor.dim %out, %z : tensor<?x0xi32>
  return %m : index
}

func.func @rows(%x: tensor<?x0xi32>, %n: index) -> index {
  %z = arith.constant 0 : index
  %flat = tensor.collapse_shape %x [[0, 1]]
      : tensor<?x0xi32> into tensor<?xi32>
  %out = tensor.expand_shape %flat [[0, 1]] output_shape [%n, 0]
      : tensor<?xi32> into tensor<?x0xi32>
  %m = tensor.dim %out, %z : tensor<?x0xi32>
  return %m : index
}
