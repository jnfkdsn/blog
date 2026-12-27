func.func @revisit(%x: i32, %n: i32) -> (i32, i32, i32) {
  %z = arith.constant 0 : i32
  %a = my.add %z, %z : i32
  %b = my.add %x, %a : i32
  %c = my.add %a, %n : i32
  return %a, %b, %c : i32, i32, i32
}
