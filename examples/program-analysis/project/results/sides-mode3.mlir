module {
  func.func @both(%arg0: i1) -> i32 {
    %c7_i32 = arith.constant 7 : i32
    %c9_i32 = arith.constant 9 : i32
    %c1_i32 = arith.constant 1 : i32
    %0 = scf.if %arg0 -> (i32) {
      scf.yield %c7_i32 : i32
    } else {
      scf.yield %c9_i32 : i32
    }
    %c1_i32_0 = arith.constant 1 : i32
    %1 = arith.andi %c1_i32, %0 : i32
    %2 = arith.addi %c1_i32_0, %1 : i32
    return %2 : i32
  }
}
