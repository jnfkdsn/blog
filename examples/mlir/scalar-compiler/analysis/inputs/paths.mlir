func.func @blocks(%c: i1, %x: i32) -> i32 {
  %p = my.clamp %x bounds(-4, 20) : i32
  cf.cond_br %c, ^take, ^skip
^take:
  %a = my.clamp %p bounds(-4, 7) : i32
  cf.br ^end(%a : i32)
^skip:
  cf.br ^end(%p : i32)
^end(%r: i32):
  %k = arith.constant 100 : i32
  %cmp = arith.cmpi slt, %r, %k : i32
  %bit = arith.extui %cmp : i1 to i32
  return %bit : i32
}

func.func @regions(%c: i1, %x: i32) -> i32 {
  %p = my.clamp %x bounds(-4, 20) : i32
  %r = scf.if %c -> i32 {
    %a = my.clamp %p bounds(-4, 7) : i32
    scf.yield %a : i32
  } else {
    scf.yield %p : i32
  }
  %k = arith.constant 100 : i32
  %cmp = arith.cmpi slt, %r, %k : i32
  %bit = arith.extui %cmp : i1 to i32
  return %bit : i32
}

func.func @dead(%x: i32) -> i32 {
  %c = arith.constant true
  cf.cond_br %c, ^take, ^skip
^take:
  %a = arith.constant 7 : i32
  cf.br ^end(%a : i32)
^skip:
  cf.br ^end(%x : i32)
^end(%r: i32):
  %k = arith.constant 100 : i32
  %cmp = arith.cmpi slt, %r, %k : i32
  %bit = arith.extui %cmp : i1 to i32
  return %bit : i32
}

// Same concrete choice as @dead. Both argument lists target the same block.
func.func @parallel(%x: i32) -> i32 {
  %c = arith.constant true
  %a = arith.constant 7 : i32
  cf.cond_br %c, ^end(%a : i32), ^end(%x : i32)
^end(%r: i32):
  %k = arith.constant 100 : i32
  %cmp = arith.cmpi slt, %r, %k : i32
  %bit = arith.extui %cmp : i1 to i32
  return %bit : i32
}
