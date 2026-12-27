func.func @known(%x: i32) -> i32 {
  %a = "my.opaque_clamp"(%x) <{lower = -4 : i32, upper = 99 : i32}> : (i32) -> i32
  %c = arith.constant 100 : i32
  %below = arith.cmpi slt, %a, %c : i32
  %r = arith.extui %below : i1 to i32
  return %r : i32
}
func.func @border(%x: i32) -> i32 {
  %a = "my.opaque_clamp"(%x) <{lower = -4 : i32, upper = 100 : i32}> : (i32) -> i32
  %c = arith.constant 100 : i32
  %below = arith.cmpi slt, %a, %c : i32
  %r = arith.extui %below : i1 to i32
  return %r : i32
}
