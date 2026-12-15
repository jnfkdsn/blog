module {
  func.func private @outside(i32) -> i32

  func.func @adjust(%cond: i1, %x: i32) -> i32 {
    %one = arith.constant 1 : i32
    %selected = scf.if %cond -> (i32) {
      %inc = arith.addi %x, %one : i32
      scf.yield %inc : i32
    } else {
      %dec = arith.subi %x, %one : i32
      scf.yield %dec : i32
    }
    return %selected : i32
  }

  func.func @early_cf(%cond: i1, %x: i32) -> i32 {
    cf.cond_br %cond, ^stop, ^work
  ^stop:
    return %x : i32
  ^work:
    %y = func.call @outside(%x) : (i32) -> i32
    return %y : i32
  }

  func.func @early_scf(%cond: i1, %x: i32) -> i32 {
    %r = scf.if %cond -> (i32) {
      scf.yield %x : i32
    } else {
      %y = func.call @outside(%x) : (i32) -> i32
      scf.yield %y : i32
    }
    return %r : i32
  }

  // Intentionally wrong when the call is observable.
  func.func @too_early(%cond: i1, %x: i32) -> i32 {
    %y = func.call @outside(%x) : (i32) -> i32
    %r = arith.select %cond, %x, %y : i32
    return %r : i32
  }

  func.func @same_target(%a: i32, %b: i32) -> i32 {
    %less = arith.cmpi slt, %a, %b : i32
    cf.cond_br %less, ^join(%a : i32), ^join(%b : i32)
  ^join(%smaller: i32):
    return %smaller : i32
  }

  func.func @both(%cond: i1, %x: i32) -> i32 {
    cf.cond_br %cond, ^left, ^right
  ^left:
    %one = arith.constant 1 : i32
    %inc = arith.addi %x, %one : i32
    cf.br ^join(%inc : i32)
  ^right:
    cf.br ^join(%x : i32)
  ^join(%selected: i32):
    %old = func.call @outside(%x) : (i32) -> i32
    return %selected : i32
  }
}
