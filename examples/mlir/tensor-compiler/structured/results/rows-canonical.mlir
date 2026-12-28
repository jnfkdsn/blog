module {
  func.func @four_to_seven(%arg0: tensor<4x0xi32>) -> index {
    %c7 = arith.constant 7 : index
    return %c7 : index
  }
  func.func @rows(%arg0: tensor<?x0xi32>, %arg1: index) -> index {
    %c0 = arith.constant 0 : index
    %dim = tensor.dim %arg0, %c0 : tensor<?x0xi32>
    return %dim : index
  }
}
