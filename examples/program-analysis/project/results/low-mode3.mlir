module {
  func.func @same(%arg0: i1) -> i32 {
    %c7_i32 = arith.constant 7 : i32
    %c7_i32_0 = arith.constant 7 : i32
    %c1_i32 = arith.constant 1 : i32
    %0 = scf.if %arg0 -> (i32) {
      scf.yield %c7_i32 : i32
    } else {
      scf.yield %c7_i32_0 : i32
    }
    %c1_i32_1 = arith.constant 1 : i32
    return %c1_i32_1 : i32
  }
  func.func @odd(%arg0: i1) -> i32 {
    %c7_i32 = arith.constant 7 : i32
    %c9_i32 = arith.constant 9 : i32
    %c1_i32 = arith.constant 1 : i32
    %0 = scf.if %arg0 -> (i32) {
      scf.yield %c7_i32 : i32
    } else {
      scf.yield %c9_i32 : i32
    }
    %c1_i32_0 = arith.constant 1 : i32
    return %c1_i32_0 : i32
  }
  func.func @mixed(%arg0: i1) -> i32 {
    %c7_i32 = arith.constant 7 : i32
    %c8_i32 = arith.constant 8 : i32
    %c1_i32 = arith.constant 1 : i32
    %0 = scf.if %arg0 -> (i32) {
      scf.yield %c7_i32 : i32
    } else {
      scf.yield %c8_i32 : i32
    }
    %1 = arith.andi %0, %c1_i32 : i32
    return %1 : i32
  }
  func.func @dead(%arg0: i1) -> i32 {
    %c7_i32 = arith.constant 7 : i32
    %c8_i32 = arith.constant 8 : i32
    %c1_i32 = arith.constant 1 : i32
    %true = arith.constant true
    %0 = scf.if %true -> (i32) {
      scf.yield %c7_i32 : i32
    } else {
      scf.yield %c8_i32 : i32
    }
    %c1_i32_0 = arith.constant 1 : i32
    return %c1_i32_0 : i32
  }
  func.func @step1(%arg0: index) -> i32 {
    %c7_i32 = arith.constant 7 : i32
    %c1_i32 = arith.constant 1 : i32
    %c1_i32_0 = arith.constant 1 : i32
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %0 = scf.for %arg1 = %c0 to %arg0 step %c1 iter_args(%arg2 = %c7_i32) -> (i32) {
      %2 = arith.addi %arg2, %c1_i32 : i32
      scf.yield %2 : i32
    }
    %1 = arith.andi %0, %c1_i32_0 : i32
    return %1 : i32
  }
  func.func @step2(%arg0: index) -> i32 {
    %c7_i32 = arith.constant 7 : i32
    %c2_i32 = arith.constant 2 : i32
    %c1_i32 = arith.constant 1 : i32
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %0 = scf.for %arg1 = %c0 to %arg0 step %c1 iter_args(%arg2 = %c7_i32) -> (i32) {
      %1 = arith.addi %arg2, %c2_i32 : i32
      scf.yield %1 : i32
    }
    %c1_i32_0 = arith.constant 1 : i32
    return %c1_i32_0 : i32
  }
}
