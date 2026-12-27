func.func private @outside(i32) -> i32

func.func private @inner(%arg: i32) -> i32 {
  %r = my.clamp %arg bounds(-4, 7) : i32
  return %r : i32
}

func.func @known_body(%c: i1, %x: i32) -> i32 {
  %p = my.clamp %x bounds(-4, 20) : i32
  %r = scf.if %c -> i32 {
    %a = func.call @inner(%p) : (i32) -> i32
    scf.yield %a : i32
  } else {
    scf.yield %p : i32
  }
  %k = arith.constant 100 : i32
  %cmp = arith.cmpi slt, %r, %k : i32
  %bit = arith.extui %cmp : i1 to i32
  return %bit : i32
}

func.func @external(%x: i32) -> i32 {
  %r = func.call @outside(%x) : (i32) -> i32
  %k = arith.constant 100 : i32
  %cmp = arith.cmpi slt, %r, %k : i32
  %bit = arith.extui %cmp : i1 to i32
  return %bit : i32
}

func.func @event(%x: i32) -> i32 {
  %a = func.call @outside(%x) : (i32) -> i32
  %r = my.clamp %a bounds(-4, 99) : i32
  %k = arith.constant 100 : i32
  %cmp = arith.cmpi slt, %r, %k : i32
  %bit = arith.extui %cmp : i1 to i32
  return %bit : i32
}

func.func @indirect(%f: (i32) -> i32, %x: i32) -> i32 {
  %r = func.call_indirect %f(%x) : (i32) -> i32
  %k = arith.constant 100 : i32
  %cmp = arith.cmpi slt, %r, %k : i32
  %bit = arith.extui %cmp : i1 to i32
  return %bit : i32
}

func.func private @id(%v: i32) -> i32 {
  return %v : i32
}

func.func @small() -> i32 {
  %s = arith.constant 20 : i32
  %r = func.call @id(%s) : (i32) -> i32
  %k = arith.constant 100 : i32
  %cmp = arith.cmpi slt, %r, %k : i32
  %bit = arith.extui %cmp : i1 to i32
  return %bit : i32
}

func.func @large() -> i32 {
  %s = arith.constant 120 : i32
  %r = func.call @id(%s) : (i32) -> i32
  %k = arith.constant 100 : i32
  %cmp = arith.cmpi slt, %r, %k : i32
  %bit = arith.extui %cmp : i1 to i32
  return %bit : i32
}
