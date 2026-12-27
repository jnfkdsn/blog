// Optional exercise. Both edges are live and carry different argument lists.
func.func @send(%c: i1, %x: i32) -> i32 {
  %p = my.limit %x bounds(#my.bounds<-4, 7>) : !my.range<-4, 7>
  %q = my.limit %x bounds(#my.bounds<0, 20>) : !my.range<0, 20>
  %k = arith.constant 11 : i32
  cf.cond_br %c, ^yes(%p : !my.range<-4, 7>), ^no(%k, %q : i32, !my.range<0, 20>)
^yes(%a: !my.range<-4, 7>):
  %u = my.as_int %a : !my.range<-4, 7>
  return %u : i32
^no(%tag: i32, %b: !my.range<0, 20>):
  %v = my.as_int %b : !my.range<0, 20>
  %r = arith.subi %tag, %v : i32
  return %r : i32
}
