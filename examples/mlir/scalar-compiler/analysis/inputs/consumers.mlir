func.func @edit(%x: i32) -> i32 {
  %v = my.clamp %x bounds(-4, 99) : i32
  %k = arith.constant 100 : i32
  %cmp = arith.cmpi slt, %v, %k : i32
  %bit = arith.extui %cmp : i1 to i32
  return %bit : i32
}

func.func @swapped(%x: i32) -> i32 {
  %v = my.clamp %x bounds(-4, 99) : i32
  %k = arith.constant 100 : i32
  %cmp = arith.cmpi sgt, %k, %v : i32
  %bit = arith.extui %cmp : i1 to i32
  return %bit : i32
}

func.func @unsigned(%x: i32) -> i32 {
  %v = my.clamp %x bounds(-4, 99) : i32
  %k = arith.constant 100 : i32
  %cmp = arith.cmpi ult, %v, %k : i32
  %bit = arith.extui %cmp : i1 to i32
  return %bit : i32
}

func.func @branch(%x: i32) -> i32 {
  %v = my.clamp %x bounds(-4, 99) : i32
  %k = arith.constant 100 : i32
  %cmp = arith.cmpi slt, %v, %k : i32
  cf.cond_br %cmp, ^ok, ^fail
^ok:
  return %v : i32
^fail:
  %e = arith.constant -999 : i32
  return %e : i32
}
