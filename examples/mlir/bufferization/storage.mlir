module {
  func.func @one(%t: tensor<4xi32>, %v: i32)
      -> (tensor<4xi32>, tensor<4xi32>) {
    %i = arith.constant 0 : index
    %updated = tensor.insert %v into %t[%i] : tensor<4xi32>
    return %t, %updated : tensor<4xi32>, tensor<4xi32>
  }
  func.func @all(%t: tensor<4xi32>, %v: i32)
      -> (tensor<4xi32>, tensor<4xi32>) {
    %updated = linalg.fill ins(%v : i32) outs(%t : tensor<4xi32>) -> tensor<4xi32>
    return %t, %updated : tensor<4xi32>, tensor<4xi32>
  }
}
