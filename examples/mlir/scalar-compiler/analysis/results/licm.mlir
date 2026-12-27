module {
  func.func private @outside(i32) -> i32
  func.func @loop(%arg0: index, %arg1: i32, %arg2: i32) -> i32 {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2_i32 = arith.constant 2 : i32
    %c0_i32 = arith.constant 0 : i32
    %0 = arith.addi %arg1, %c2_i32 : i32
    %1 = arith.divsi %0, %c2_i32 : i32
    %2 = scf.for %arg3 = %c0 to %arg0 step %c1 iter_args(%arg4 = %c0_i32) -> (i32) {
      %3 = arith.divsi %arg1, %arg2 : i32
      %4 = func.call @outside(%1) : (i32) -> i32
      %5 = arith.addi %3, %1 : i32
      %6 = arith.addi %arg4, %5 : i32
      scf.yield %6 : i32
    }
    return %2 : i32
  }
  func.func @unused(%arg0: i32, %arg1: i32) -> i32 {
    %0 = arith.divsi %arg0, %arg1 : i32
    %1 = call @outside(%arg0) : (i32) -> i32
    return %arg0 : i32
  }
}
