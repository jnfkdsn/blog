module {
  func.func private @outside(i32) -> i32
  func.func @once(%arg0: i32) -> i32 {
    %true = arith.constant true
    %0 = scf.if %true -> (i32) {
      %c2_i32 = arith.constant 2 : i32
      %1 = arith.addi %arg0, %c2_i32 : i32
      scf.yield %1 : i32
    } else {
      scf.yield %arg0 : i32
    }
    return %0 : i32
  }
  func.func @guarded(%arg0: i1, %arg1: i32) -> i32 {
    %0 = scf.if %arg0 -> (i32) {
      %1 = func.call @outside(%arg1) : (i32) -> i32
      %c2_i32 = arith.constant 2 : i32
      %2 = arith.addi %arg1, %c2_i32 : i32
      scf.yield %2 : i32
    } else {
      scf.yield %arg1 : i32
    }
    return %0 : i32
  }
}
