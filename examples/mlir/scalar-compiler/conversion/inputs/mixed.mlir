func.func private @keep(%x: !my.range<-4, 7>) -> !my.range<-4, 7> {
  return %x : !my.range<-4, 7>
}
func.func @both(%x: i32) -> i32 {
  %p = my.limit %x bounds(#my.bounds<-4, 7>) : !my.range<-4, 7>
  %a = my.as_int %p : !my.range<-4, 7>
  %b = func.call @keep(%p) : (!my.range<-4, 7>) -> !my.range<-4, 7>
  %v = my.as_int %b : !my.range<-4, 7>
  %s = arith.addi %a, %v : i32
  return %s : i32
}
