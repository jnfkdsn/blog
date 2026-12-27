module {
  func.func @shape0(%arg0: tensor<?x4xf32>) -> tensor<?x4xf32> {
    %c0 = arith.constant 0 : index
    %dim = tensor.dim %arg0, %c0 : tensor<?x4xf32>
    %0 = my.add_one %arg0 : tensor<?x4xf32>
    return %0 : tensor<?x4xf32>
  }
  func.func @shape1(%arg0: tensor<0x4xf32>) -> tensor<0x4xf32> {
    %0 = my.add_one %arg0 : tensor<0x4xf32>
    return %0 : tensor<0x4xf32>
  }
  func.func @shape2(%arg0: tensor<?x?xf32>) -> tensor<?x?xf32> {
    %c0 = arith.constant 0 : index
    %dim = tensor.dim %arg0, %c0 : tensor<?x?xf32>
    %c1 = arith.constant 1 : index
    %dim_0 = tensor.dim %arg0, %c1 : tensor<?x?xf32>
    %0 = my.add_one %arg0 : tensor<?x?xf32>
    return %0 : tensor<?x?xf32>
  }
  func.func @rows(%arg0: tensor<?x4xf32>) -> index {
    %c0 = arith.constant 0 : index
    %dim = tensor.dim %arg0, %c0 : tensor<?x4xf32>
    %0 = my.add_one %arg0 : tensor<?x4xf32>
    %c0_0 = arith.constant 0 : index
    return %dim : index
  }
}
