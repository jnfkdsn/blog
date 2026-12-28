func.func @patch(%x: tensor<?x5xi32>, %v: i32) -> (i32, i32, index) {
  %one = arith.constant 1 : index
  %two = arith.constant 2 : index
  %zero = arith.constant 0 : index
  %y = tensor.insert %v into %x[%one, %two] : tensor<?x5xi32>
  %old = tensor.extract %x[%one, %two] : tensor<?x5xi32>
  %now = tensor.extract %y[%one, %two] : tensor<?x5xi32>
  %rows = tensor.dim %y, %zero : tensor<?x5xi32>
  return %old, %now, %rows : i32, i32, index
}

func.func @stripe(%x: tensor<2x5xi32>) -> tensor<2x5xi32> {
  %v = tensor.extract_slice %x[1, 0] [1, 3] [1, 2]
      : tensor<2x5xi32> to tensor<3xi32>
  %y = tensor.insert_slice %v into %x[0, 0] [1, 3] [1, 2]
      : tensor<3xi32> into tensor<2x5xi32>
  return %y : tensor<2x5xi32>
}

func.func @join(%l: tensor<2x2xi32>, %r: tensor<2x3xi32>) -> tensor<2x5xi32> {
  %x = tensor.concat dim(1) %l, %r
      : (tensor<2x2xi32>, tensor<2x3xi32>) -> tensor<2x5xi32>
  return %x : tensor<2x5xi32>
}

func.func @restore(%x: tensor<?x3x3xi32>) -> tensor<?x3x3xi32> {
  %zero = arith.constant 0 : index
  %m = tensor.dim %x, %zero : tensor<?x3x3xi32>
  %flat = tensor.collapse_shape %x [[0, 1], [2]]
      : tensor<?x3x3xi32> into tensor<?x3xi32>
  %out = tensor.expand_shape %flat [[0, 1], [2]] output_shape [%m, 3, 3]
      : tensor<?x3xi32> into tensor<?x3x3xi32>
  return %out : tensor<?x3x3xi32>
}
