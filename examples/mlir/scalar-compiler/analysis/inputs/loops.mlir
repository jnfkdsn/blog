func.func @carry(%n: index, %x: i32) -> i32 {
  %zero = arith.constant 0 : index
  %one = arith.constant 1 : index
  %r = scf.for %i = %zero to %n step %one iter_args(%v = %x) -> (i32) {
    %next = my.clamp %v bounds(-4, 7) : i32
    scf.yield %next : i32
  }
  %k = arith.constant 100 : i32
  %cmp = arith.cmpi slt, %r, %k : i32
  %bit = arith.extui %cmp : i1 to i32
  return %bit : i32
}

func.func @seeded(%n: index, %x: i32) -> i32 {
  %zero = arith.constant 0 : index
  %one = arith.constant 1 : index
  %seed = my.clamp %x bounds(-4, 20) : i32
  %r = scf.for %i = %zero to %n step %one iter_args(%v = %seed) -> (i32) {
    %next = my.clamp %v bounds(-4, 7) : i32
    scf.yield %next : i32
  }
  %k = arith.constant 100 : i32
  %cmp = arith.cmpi slt, %r, %k : i32
  %bit = arith.extui %cmp : i1 to i32
  return %bit : i32
}

func.func @late(%again: i1, %x: i32) -> i32 {
  %seed = arith.constant 20 : i32
  cf.br ^head(%seed, %again : i32, i1)
^head(%t: i32, %go: i1):
  %k = arith.constant 100 : i32
  %cmp = arith.cmpi slt, %t, %k : i32
  cf.cond_br %go, ^body, ^exit
^body:
  %high = arith.constant 120 : i32
  %stop = arith.constant false
  cf.br ^head(%high, %stop : i32, i1)
^exit:
  %bit = arith.extui %cmp : i1 to i32
  return %bit : i32
}
