func.func @latest(%t: tensor<4xi32>, %x: i32) -> (tensor<4xi32>, i32) {
  %i = arith.constant 0 : index
  %next = tensor.insert %x into %t[%i] : tensor<4xi32>
  %v = tensor.extract %next[%i] : tensor<4xi32>
  return %next, %v : tensor<4xi32>, i32
}
func.func @both(%t: tensor<4xi32>, %x: i32) -> (tensor<4xi32>, i32) {
  %i = arith.constant 0 : index
  %next = tensor.insert %x into %t[%i] : tensor<4xi32>
  %v = tensor.extract %t[%i] : tensor<4xi32>
  return %next, %v : tensor<4xi32>, i32
}
