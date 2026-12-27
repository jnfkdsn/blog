func.func @split(%x: i32) -> i32 {
  %v = my.clamp %x bounds(-4, 99) : i32
  %k = arith.constant 100 : i32
  %lo = arith.constant 7 : i32
  %hi = arith.constant 120 : i32
  %c = arith.cmpi slt, %v, %k : i32
  cf.cond_br %c, ^yes, ^no
^yes:
  cf.br ^end(%lo : i32)
^no:
  cf.br ^end(%hi : i32)
^end(%t: i32):
  %ok = arith.cmpi slt, %t, %k : i32
  %bit = arith.extui %ok : i1 to i32
  return %bit : i32
}

func.func @parallel(%x: i32) -> i32 {
  %v = my.clamp %x bounds(-4, 99) : i32
  %k = arith.constant 100 : i32
  %lo = arith.constant 7 : i32
  %hi = arith.constant 120 : i32
  %c = arith.cmpi slt, %v, %k : i32
  cf.cond_br %c, ^end(%lo : i32), ^end(%hi : i32)
^end(%t: i32):
  %ok = arith.cmpi slt, %t, %k : i32
  %bit = arith.extui %ok : i1 to i32
  return %bit : i32
}
