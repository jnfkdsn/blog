module {
  func.func @rows(%arg0: tensor<?x4xf32>) -> index {
    %c0 = arith.constant 0 : index
    %dim = tensor.dim %arg0, %c0 : tensor<?x4xf32>
    return %dim : index
  }
}
