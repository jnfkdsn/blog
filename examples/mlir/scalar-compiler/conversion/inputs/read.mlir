func.func @clip(%x: i32) -> i32 {
  %p = my.limit %x bounds(#my.bounds<-4, 7>) : !my.range<-4, 7>
  %v = my.as_int %p : !my.range<-4, 7>
  return %v : i32
}
