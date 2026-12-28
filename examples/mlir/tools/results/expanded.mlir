module {
  func.func @lookup() -> i32 {
    %c17_i32 = arith.constant 17 : i32
    %c7_i32 = arith.constant 7 : i32
    %0 = arith.addi %c17_i32, %c7_i32 : i32
    return %0 : i32
  }
}
