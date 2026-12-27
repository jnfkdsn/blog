func.func @two(%x: i32) -> i32 {
  %a = my.clamp %x bounds(-4, 7) : i32
  %b = "my.opaque_clamp"(%a) <{lower = 0 : i32, upper = 5 : i32}> : (i32) -> i32
  return %b : i32
}
