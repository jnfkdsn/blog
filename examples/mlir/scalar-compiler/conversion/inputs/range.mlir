func.func private @relay(%c: i1, %v: !my.range<-4, 7>) -> !my.range<-4, 7> {
  cf.cond_br %c, ^yes, ^no
^yes:
  cf.br ^end(%v : !my.range<-4, 7>)
^no:
  %x = arith.constant 2 : i32
  %s = my.limit %x bounds(#my.bounds<-4, 7>) : !my.range<-4, 7>
  cf.br ^end(%s : !my.range<-4, 7>)
^end(%r: !my.range<-4, 7>):
  return %r : !my.range<-4, 7>
}

func.func @choose(%c: i1, %x: i32) -> i32 {
  %p = my.limit %x bounds(#my.bounds<-4, 7>) : !my.range<-4, 7>
  %v = func.call @relay(%c, %p) : (i1, !my.range<-4, 7>) -> !my.range<-4, 7>
  %r = my.as_int %v : !my.range<-4, 7>
  return %r : i32
}

func.func @pick(%c: i1, %x: i32) -> i32 {
  %p = my.limit %x bounds(#my.bounds<-4, 7>) : !my.range<-4, 7>
  %v = scf.if %c -> (!my.range<-4, 7>) {
    scf.yield %p : !my.range<-4, 7>
  } else {
    %n = arith.constant 2 : i32
    %s = my.limit %n bounds(#my.bounds<-4, 7>) : !my.range<-4, 7>
    scf.yield %s : !my.range<-4, 7>
  }
  %r = my.as_int %v : !my.range<-4, 7>
  return %r : i32
}
