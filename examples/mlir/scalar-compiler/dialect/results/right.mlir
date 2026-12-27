module {
  func.func @side(%arg0: i32) -> i32 {
    %c0_i32 = arith.constant 0 : i32
    %0 = my.add %c0_i32, %arg0 : i32
    return %0 : i32
  }
}
