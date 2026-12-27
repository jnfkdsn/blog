func.func @unused(%x: i32) -> i32 {
  %one = arith.constant 1 : i32
  %dead = arith.addi %x, %one : i32
  return %x : i32
}
