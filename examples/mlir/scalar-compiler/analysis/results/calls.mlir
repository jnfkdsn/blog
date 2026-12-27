module {
  func.func private @outside(i32) -> i32
  func.func private @inner(%arg0: i32) -> i32 {
    %0 = my.clamp %arg0 bounds(-4, 7) : i32
    return %0 : i32
  }
  func.func @known_body(%arg0: i1, %arg1: i32) -> i32 {
    %0 = my.clamp %arg1 bounds(-4, 20) : i32
    %1 = scf.if %arg0 -> (i32) {
      %3 = func.call @inner(%0) : (i32) -> i32
      scf.yield %3 : i32
    } else {
      scf.yield %0 : i32
    }
    %c100_i32 = arith.constant 100 : i32
    %true = arith.constant true
    %2 = arith.extui %true : i1 to i32
    return %2 : i32
  }
  func.func @external(%arg0: i32) -> i32 {
    %0 = call @outside(%arg0) : (i32) -> i32
    %c100_i32 = arith.constant 100 : i32
    %1 = arith.cmpi slt, %0, %c100_i32 : i32
    %2 = arith.extui %1 : i1 to i32
    return %2 : i32
  }
  func.func @event(%arg0: i32) -> i32 {
    %0 = call @outside(%arg0) : (i32) -> i32
    %1 = my.clamp %0 bounds(-4, 99) : i32
    %c100_i32 = arith.constant 100 : i32
    %true = arith.constant true
    %2 = arith.extui %true : i1 to i32
    return %2 : i32
  }
  func.func @indirect(%arg0: (i32) -> i32, %arg1: i32) -> i32 {
    %0 = call_indirect %arg0(%arg1) : (i32) -> i32
    %c100_i32 = arith.constant 100 : i32
    %1 = arith.cmpi slt, %0, %c100_i32 : i32
    %2 = arith.extui %1 : i1 to i32
    return %2 : i32
  }
  func.func private @id(%arg0: i32) -> i32 {
    return %arg0 : i32
  }
  func.func @small() -> i32 {
    %c20_i32 = arith.constant 20 : i32
    %0 = call @id(%c20_i32) : (i32) -> i32
    %c100_i32 = arith.constant 100 : i32
    %1 = arith.cmpi slt, %0, %c100_i32 : i32
    %2 = arith.extui %1 : i1 to i32
    return %2 : i32
  }
  func.func @large() -> i32 {
    %c120_i32 = arith.constant 120 : i32
    %0 = call @id(%c120_i32) : (i32) -> i32
    %c100_i32 = arith.constant 100 : i32
    %1 = arith.cmpi slt, %0, %c100_i32 : i32
    %2 = arith.extui %1 : i1 to i32
    return %2 : i32
  }
}
