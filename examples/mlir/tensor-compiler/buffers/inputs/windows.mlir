func.func @window(%x: tensor<8xi32>, %p: tensor<4xi32>) -> (tensor<8xi32>,i32) {
  %i = arith.constant 0 : index
  %old = tensor.extract_slice %x[4] [4] [1] : tensor<8xi32> to tensor<4xi32>
  %y = tensor.insert_slice %p into %x[0] [4] [1] : tensor<4xi32> into tensor<8xi32>
  %v = tensor.extract %old[%i] : tensor<4xi32>
  return %y, %v : tensor<8xi32>, i32
}
