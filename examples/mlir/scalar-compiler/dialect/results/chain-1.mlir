module {
  func.func @rows(%arg0: tensor<?x4xf32>) -> index {
    %c0 = arith.constant 0 : index
    %0 = my.add_one %arg0 : tensor<?x4xf32>
    %dim = tensor.dim %0, %c0 : tensor<?x4xf32>
    return %dim : index
  }
}
