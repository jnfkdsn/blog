module {
  func.func @same(%arg0: i1) -> i32 {
    %c1_i32 = arith.constant 1 : i32
    %c7_i32 = arith.constant 7 : i32
    return %c1_i32 : i32
  }
  func.func @odd(%arg0: i1) -> i32 {
    %c1_i32 = arith.constant 1 : i32
    %c9_i32 = arith.constant 9 : i32
    %c7_i32 = arith.constant 7 : i32
    %0 = scf.if %arg0 -> (i32) {
      scf.yield %c7_i32 : i32
    } else {
      scf.yield %c9_i32 : i32
    }
    %1 = arith.andi %0, %c1_i32 : i32
    return %1 : i32
  }
  func.func @mixed(%arg0: i1) -> i32 {
    %c1_i32 = arith.constant 1 : i32
    %c8_i32 = arith.constant 8 : i32
    %c7_i32 = arith.constant 7 : i32
    %0 = scf.if %arg0 -> (i32) {
      scf.yield %c7_i32 : i32
    } else {
      scf.yield %c8_i32 : i32
    }
    %1 = arith.andi %0, %c1_i32 : i32
    return %1 : i32
  }
  func.func @inside(%arg0: i1) -> i32 {
    %c1_i32 = arith.constant 1 : i32
    %c9_i32 = arith.constant 9 : i32
    %c7_i32 = arith.constant 7 : i32
    return %c1_i32 : i32
  }
}
