module {
  func.func @revisit(%arg0: i32, %arg1: i32) -> (i32, i32, i32) {
    %c0_i32 = arith.constant 0 : i32
    %0 = my.add %c0_i32, %arg1 : i32
    return %c0_i32, %arg0, %0 : i32, i32, i32
  }
}
