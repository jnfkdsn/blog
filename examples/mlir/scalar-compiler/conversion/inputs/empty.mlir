func.func @erase_unit(%x: i32, %unit: tuple<>, %y: i32) -> i32 {
  %v = arith.subi %x, %y : i32
  return %v : i32
}
