func.func @slice(%a: tensor<3x4xi32>, %b: tensor<4x5xi32>, %c: tensor<3x5xi32>)
    -> (tensor<1x2xi32>, tensor<1x2xi32>) {
  %p = linalg.matmul ins(%a, %b : tensor<3x4xi32>, tensor<4x5xi32>)
                     outs(%c : tensor<3x5xi32>) -> tensor<3x5xi32>
  %adjacent = tensor.extract_slice %p[2, 1] [1, 2] [1, 1]
      : tensor<3x5xi32> to tensor<1x2xi32>
  %strided = tensor.extract_slice %p[2, 1] [1, 2] [1, 2]
      : tensor<3x5xi32> to tensor<1x2xi32>
  return %adjacent, %strided : tensor<1x2xi32>, tensor<1x2xi32>
}
