func.func @pick(%c: i1, %x: i32) -> i32 {
  %p = my.limit %x bounds(#my.bounds<-4, 7>) : !my.range<-4, 7>
  %n = arith.constant 2 : i32
  %s = my.limit %n bounds(#my.bounds<-4, 7>) : !my.range<-4, 7>
  %v = scf.if %c -> (!my.range<-4, 7>) {
    scf.yield %p : !my.range<-4, 7>
  } else {
    scf.yield %s : !my.range<-4, 7>
  }
  %r = my.as_int %v : !my.range<-4, 7>
  return %r : i32
}
