func.func @partial(%x: tensor<4xi32> {bufferization.writable = true}, %v: i32) -> tensor<4xi32> {
  %i = arith.constant 0 : index
  %y = tensor.insert %v into %x[%i] : tensor<4xi32>
  return %y : tensor<4xi32>
}
