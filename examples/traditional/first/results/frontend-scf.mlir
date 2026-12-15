module {
  func.func private @outside(i32) -> i32
  func.func @choose(%arg0: i1, %arg1: i32) -> i32 {
    %0 = scf.if %arg0 -> (i32) {
      %c1_i32 = arith.constant 1 : i32
      %1 = arith.addi %arg1, %c1_i32 : i32
      scf.yield %1 : i32
    } else {
      scf.yield %arg1 : i32
    }
    return %0 : i32
  }
  func.func @count(%arg0: i1, %arg1: i32) -> i32 {
    %c0_i32 = arith.constant 0 : i32
    %0:2 = scf.while (%arg2 = %arg1, %arg3 = %c0_i32) : (i32, i32) -> (i32, i32) {
      %c3_i32 = arith.constant 3 : i32
      %1 = arith.cmpi slt, %arg3, %c3_i32 : i32
      scf.condition(%1) %arg2, %arg3 : i32, i32
    } do {
    ^bb0(%arg2: i32, %arg3: i32):
      %c1_i32 = arith.constant 1 : i32
      %1 = arith.addi %arg2, %c1_i32 : i32
      %c1_i32_0 = arith.constant 1 : i32
      %2 = arith.addi %arg3, %c1_i32_0 : i32
      scf.yield %1, %2 : i32, i32
    }
    return %0#0 : i32
  }
  func.func @early(%arg0: i1, %arg1: i32) -> i32 {
    %0 = scf.if %arg0 -> (i32) {
      scf.yield %arg1 : i32
    } else {
      %1 = func.call @outside(%arg1) : (i32) -> i32
      scf.yield %1 : i32
    }
    return %0 : i32
  }
  func.func @shadow(%arg0: i1, %arg1: i32) -> i32 {
    scf.if %arg0 {
      %c7_i32 = arith.constant 7 : i32
      %0 = func.call @outside(%c7_i32) : (i32) -> i32
    } else {
    }
    return %arg1 : i32
  }
  func.func @update(%arg0: i1, %arg1: i32) -> i32 {
    %0 = scf.if %arg0 -> (i32) {
      %c7_i32 = arith.constant 7 : i32
      %1 = func.call @outside(%c7_i32) : (i32) -> i32
      scf.yield %c7_i32 : i32
    } else {
      scf.yield %arg1 : i32
    }
    return %0 : i32
  }
}
