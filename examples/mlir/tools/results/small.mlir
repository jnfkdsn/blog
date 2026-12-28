module {
  func.func @lookup() -> i32 {
    %c17_i32 = arith.constant 17 : i32
    %c0_i32 = arith.constant 0 : i32
    %0 = "my.advance"(%c17_i32) {count = 2 : i32, step = 4 : i32} : (i32) -> i32
    %1 = arith.addi %0, %c0_i32 : i32
    %2 = "my.advance"(%1) {count = -1 : i32, step = 1 : i32} : (i32) -> i32
    return %2 : i32
  }
}
