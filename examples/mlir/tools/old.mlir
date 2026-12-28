module {
  func.func @lookup() -> i32 {
    %x = arith.constant 17 : i32
    %a = "my.advance"(%x) {count = 2 : i32} : (i32) -> i32
    return %a : i32
  }
}
