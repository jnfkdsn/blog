module {
  func.func private @outside(i32) -> i32
  func.func @update(%arg0: i1, %arg1: i32) -> i32 {
    %0 = scf.if %arg0 -> (i32) {
      %c1_i32 = arith.constant 1 : i32
      %2 = arith.addi %arg1, %c1_i32 : i32
      %3 = func.call @outside(%2) : (i32) -> i32
      scf.yield %2 : i32
    } else {
      scf.yield %arg1 : i32
    }
    %1 = arith.addi %0, %0 : i32
    return %1 : i32
  }
}
