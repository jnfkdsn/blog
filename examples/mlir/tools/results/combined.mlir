module {
  func.func @lookup() -> i32 {
    %c17_i32 = arith.constant 17 : i32
    %0 = "my.advance"(%c17_i32) {count = 7 : i32, step = 1 : i32} : (i32) -> i32
    return %0 : i32
  }
}
