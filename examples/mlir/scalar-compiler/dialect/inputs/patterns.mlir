func.func @shared(%x: i32, %n: i32) -> (i32, i32, i32, i32, i32) {
  %z = arith.constant 0 : i32
  %one = arith.constant 1 : i32
  %root = my.add %x, %z : i32
  %consumer = my.add %root, %one : i32
  %again = my.add %root, %z : i32
  %left = my.add %z, %x : i32
  %unknown = my.add %x, %n : i32
  return %root, %consumer, %again, %left, %unknown : i32, i32, i32, i32, i32
}
