module {
  func.func private @outside(i32) -> i32
  func.func @update(%arg0: i1, %arg1: i32) -> i32 {
    %0 = scf.if %arg0 -> (i32) {
      %c0_i32 = arith.constant 0 : i32
      %2 = func.call @outside(%arg1) : (i32) -> i32
      scf.yield %arg1 : i32
    } else {
      scf.yield %arg1 : i32
    }
    %1 = arith.addi %0, %0 : i32
    return %1 : i32
  }
}
