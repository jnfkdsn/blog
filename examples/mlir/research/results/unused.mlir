module {
  func.func @gate(%arg0: i1, %arg1: tensor<7xi32>, %arg2: memref<i32>) -> tensor<7xi32> {
    %c-4_i32 = arith.constant -4 : i32
    %c99_i32 = arith.constant 99 : i32
    return %arg1 : tensor<7xi32>
  }
}
