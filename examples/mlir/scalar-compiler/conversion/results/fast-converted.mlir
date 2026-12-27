module {
  func.func private @outside(i32) -> i32
  func.func @decide(%arg0: i1, %arg1: i32) -> i32 {
    %0 = call @outside(%arg1) : (i32) -> i32
    %c0_i32 = arith.constant 0 : i32
    %c99_i32 = arith.constant 99 : i32
    %1 = arith.maxsi %0, %c0_i32 : i32
    %2 = arith.minsi %1, %c99_i32 : i32
    %3 = scf.if %arg0 -> (i32) {
      %5 = func.call @outside(%2) : (i32) -> i32
      %c0_i32_0 = arith.constant 0 : i32
      %c7_i32 = arith.constant 7 : i32
      %6 = arith.maxsi %5, %c0_i32_0 : i32
      %7 = arith.minsi %6, %c7_i32 : i32
      scf.yield %7 : i32
    } else {
      scf.yield %2 : i32
    }
    %4 = call @outside(%3) : (i32) -> i32
    return %4 : i32
  }
}
