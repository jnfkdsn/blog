module {
  func.func @update(%x: tensor<4xi32>, %v: i32) -> tensor<4xi32> {
    %i = arith.constant 0 : index
    %r = tensor.insert %v into %x[%i] : tensor<4xi32>
    return %r : tensor<4xi32>
  }
  func.func @observe(%x: tensor<4xi32>, %v: i32) -> (tensor<4xi32>, i32) {
    %i = arith.constant 0 : index
    %r = tensor.insert %v into %x[%i] : tensor<4xi32>
    %old = tensor.extract %x[%i] : tensor<4xi32>
    return %r, %old : tensor<4xi32>, i32
  }
  func.func @early(%x: tensor<4xi32>, %v: i32) -> (tensor<4xi32>, i32) {
    %i = arith.constant 0 : index
    %old = tensor.extract %x[%i] : tensor<4xi32>
    %r = tensor.insert %v into %x[%i] : tensor<4xi32>
    return %r, %old : tensor<4xi32>, i32
  }
  func.func @fill(%x: tensor<4xi32>, %v: i32) -> (tensor<4xi32>, i32) {
    %i = arith.constant 0 : index
    %r = linalg.fill ins(%v : i32) outs(%x : tensor<4xi32>) -> tensor<4xi32>
    %old = tensor.extract %x[%i] : tensor<4xi32>
    return %r, %old : tensor<4xi32>, i32
  }
}
