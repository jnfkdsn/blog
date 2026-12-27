module {
  func.func @rows(%arg0: tensor<?x4xf32>) -> index {
    %c0 = arith.constant 0 : index
    %dim = tensor.dim %arg0, %c0 : tensor<?x4xf32>
    %c0_0 = arith.constant 0 : index
    %dim_1 = tensor.dim %arg0, %c0_0 : tensor<?x4xf32>
    %0 = my.add_one %arg0 : tensor<?x4xf32>
    %c0_2 = arith.constant 0 : index
    %c0_3 = arith.constant 0 : index
    %dim_4 = tensor.dim %0, %c0_3 : tensor<?x4xf32>
    %1 = my.add_one %0 : tensor<?x4xf32>
    %c0_5 = arith.constant 0 : index
    return %dim_1 : index
  }
}
