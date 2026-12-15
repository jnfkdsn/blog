module {
  func.func private @outside(i32) -> i32
  func.func @nested(%arg0: i1, %arg1: i32) -> i32 {
    %0 = scf.if %arg0 -> (i32) {
      %c0_i32 = arith.constant 0 : i32
      %1 = arith.cmpi sgt, %arg1, %c0_i32 : i32
      %2 = scf.if %1 -> (i32) {
        %3 = func.call @outside(%arg1) : (i32) -> i32
        scf.yield %3 : i32
      } else {
        %c1_i32 = arith.constant 1 : i32
        %3 = arith.addi %arg1, %c1_i32 : i32
        %4 = func.call @outside(%3) : (i32) -> i32
        %c7_i32 = arith.constant 7 : i32
        %5 = func.call @outside(%c7_i32) : (i32) -> i32
        scf.yield %5 : i32
      }
      scf.yield %2 : i32
    } else {
      %1 = func.call @outside(%arg1) : (i32) -> i32
      %c7_i32 = arith.constant 7 : i32
      %2 = func.call @outside(%c7_i32) : (i32) -> i32
      scf.yield %2 : i32
    }
    return %0 : i32
  }
  func.func @shadow(%arg0: i1, %arg1: i32) -> i32 {
    scf.if %arg0 {
      %c1_i32 = arith.constant 1 : i32
      %0 = arith.addi %arg1, %c1_i32 : i32
      %1 = func.call @outside(%0) : (i32) -> i32
    } else {
    }
    return %arg1 : i32
  }
  func.func @update(%arg0: i1, %arg1: i32) -> i32 {
    %0 = scf.if %arg0 -> (i32) {
      %c1_i32 = arith.constant 1 : i32
      %1 = arith.addi %arg1, %c1_i32 : i32
      %2 = func.call @outside(%1) : (i32) -> i32
      scf.yield %1 : i32
    } else {
      scf.yield %arg1 : i32
    }
    return %0 : i32
  }
}
