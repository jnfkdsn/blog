module {
  func.func @restore(%arg0: tensor<?x?x3xi32>) -> tensor<?x?x3xi32> {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %dim = tensor.dim %arg0, %c0 : tensor<?x?x3xi32>
    %dim_0 = tensor.dim %arg0, %c1 : tensor<?x?x3xi32>
    %collapsed = tensor.collapse_shape %arg0 [[0, 1], [2]] : tensor<?x?x3xi32> into tensor<?x3xi32>
    %expanded = tensor.expand_shape %collapsed [[0, 1], [2]] output_shape [%dim, %dim_0, 3] : tensor<?x3xi32> into tensor<?x?x3xi32>
    return %expanded : tensor<?x?x3xi32>
  }
}
