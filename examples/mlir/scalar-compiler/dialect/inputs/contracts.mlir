func.func @apply(%x: i32) -> i32 {
  %a = my.clamp %x bounds(-4, 7) : i32
  return %a : i32
}
func.func @unused(%x: i32) {
  %a = my.clamp %x bounds(-4, 7) : i32
  %b = "my.opaque_clamp"(%x) <{lower = -4 : i32, upper = 7 : i32}> : (i32) -> i32
  %c = my.limit %x bounds(#my.bounds<-4, 7>) : !my.range<-4, 7>
  return
}
