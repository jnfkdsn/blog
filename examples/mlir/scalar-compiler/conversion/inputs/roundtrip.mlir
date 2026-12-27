func.func @cancel(%x: i32) -> i32 {
  %a = builtin.unrealized_conversion_cast %x : i32 to !my.range<-4, 7>
  %b = builtin.unrealized_conversion_cast %a : !my.range<-4, 7> to i32
  return %b : i32
}
