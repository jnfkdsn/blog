func.func @first(%x: i32) -> i32 {
  %a = "my.advance"(%x) {count = 2 : i32, step = 4 : i32} : (i32) -> i32
  %b = "my.advance"(%a) {count = -1 : i32, step = 1 : i32} : (i32) -> i32
  return %a : i32
}
