// Diagnostic only. The two operations use the same SSA value.
module {
  func.func @both(%cond: i1) -> i32 {
    %a = arith.constant 7 : i32
    %b = arith.constant 9 : i32
    %one = arith.constant 1 : i32
    %s = scf.if %cond -> i32 {
      scf.yield %a : i32
    } else {
      scf.yield %b : i32
    }
    %right = arith.andi %s, %one : i32
    %left = arith.andi %one, %s : i32
    %out = arith.addi %right, %left : i32
    return %out : i32
  }
}
