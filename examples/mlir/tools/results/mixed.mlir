module {
  func.func @lookup() -> i32 {
    %c17_i32 = arith.constant 17 : i32
    %0 = "my.advance"(%c17_i32) {count = 2 : i32, step = 4 : i32} : (i32) -> i32
    %1 = "my.advance"(%c17_i32) {count = 1 : i32, step = 1 : i32} : (i32) -> i32
    return %1 : i32
  }
}
