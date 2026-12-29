module {
  func.func private @outside(i32) -> i32
  func.func @known_body(%arg0: i1, %arg1: i32) -> i32 {
    %c7_i32 = arith.constant 7 : i32
    %c100_i32 = arith.constant 100 : i32
    %c-4_i32 = arith.constant -4 : i32
    %c20_i32 = arith.constant 20 : i32
    %0 = arith.maxsi %arg1, %c-4_i32 : i32
    %1 = arith.minsi %0, %c20_i32 : i32
    %2 = scf.if %arg0 -> (i32) {
      %5 = arith.maxsi %1, %c-4_i32 : i32
      %6 = arith.minsi %5, %c7_i32 : i32
      scf.yield %6 : i32
    } else {
      scf.yield %1 : i32
    }
    %3 = arith.cmpi slt, %2, %c100_i32 : i32
    %4 = arith.extui %3 : i1 to i32
    return %4 : i32
  }
  func.func @external(%arg0: i32) -> i32 {
    %c100_i32 = arith.constant 100 : i32
    %0 = call @outside(%arg0) : (i32) -> i32
    %1 = arith.cmpi slt, %0, %c100_i32 : i32
    %2 = arith.extui %1 : i1 to i32
    return %2 : i32
  }
  func.func @event(%arg0: i32) -> i32 {
    %c100_i32 = arith.constant 100 : i32
    %c99_i32 = arith.constant 99 : i32
    %c-4_i32 = arith.constant -4 : i32
    %0 = call @outside(%arg0) : (i32) -> i32
    %1 = arith.maxsi %0, %c-4_i32 : i32
    %2 = arith.minsi %1, %c99_i32 : i32
    %3 = arith.cmpi slt, %2, %c100_i32 : i32
    %4 = arith.extui %3 : i1 to i32
    return %4 : i32
  }
  func.func @indirect(%arg0: (i32) -> i32, %arg1: i32) -> i32 {
    %c100_i32 = arith.constant 100 : i32
    %0 = call_indirect %arg0(%arg1) : (i32) -> i32
    %1 = arith.cmpi slt, %0, %c100_i32 : i32
    %2 = arith.extui %1 : i1 to i32
    return %2 : i32
  }
  func.func @small() -> i32 {
    %c1_i32 = arith.constant 1 : i32
    return %c1_i32 : i32
  }
  func.func @large() -> i32 {
    %c0_i32 = arith.constant 0 : i32
    return %c0_i32 : i32
  }
}
