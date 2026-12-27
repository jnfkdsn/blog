func.func @side(%x: i32) -> i32 {
  %z = arith.constant 0 : i32
  %left = my.add %z, %x : i32
  return %left : i32
}
