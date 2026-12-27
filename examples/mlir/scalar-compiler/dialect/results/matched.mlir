module {
  func.func @shared(%arg0: i32, %arg1: i32) -> (i32, i32, i32, i32, i32) {
    %c0_i32 = arith.constant 0 : i32
    %c1_i32 = arith.constant 1 : i32
    %0 = my.add %arg0, %c1_i32 : i32
    %1 = my.add %c0_i32, %arg0 : i32
    %2 = my.add %arg0, %arg1 : i32
    return %arg0, %0, %arg0, %1, %2 : i32, i32, i32, i32, i32
  }
}
