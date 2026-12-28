module {
  func.func @noise(%x: i32) -> i32 {
    %t = "my.advance"(%x) {count = 3 : i32, step = 2 : i32} : (i32) -> i32
    return %t : i32
  }
  func.func @lookup() -> i32 {
    %x = arith.constant 17 : i32
    %z = arith.constant 0 : i32
    %a = "my.advance"(%x) {count = 2 : i32, step = 4 : i32} : (i32) -> i32
    %b = arith.addi %a, %z : i32
    %c = "my.advance"(%b) {count = -1 : i32, step = 1 : i32} : (i32) -> i32
    return %c : i32
  }
  func.func @other() -> i32 {
    %n = arith.constant 18 : i32
    return %n : i32
  }
}
