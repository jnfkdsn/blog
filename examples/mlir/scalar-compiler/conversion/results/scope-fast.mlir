module {
  func.func @join(%arg0: i1, %arg1: i32) -> i32 {
    %0 = scf.if %arg0 -> (i32) {
      %c-4_i32 = arith.constant -4 : i32
      %c7_i32 = arith.constant 7 : i32
      %3 = arith.maxsi %arg1, %c-4_i32 : i32
      %4 = arith.minsi %3, %c7_i32 : i32
      scf.yield %4 : i32
    } else {
      scf.yield %arg1 : i32
    }
    %c100_i32 = arith.constant 100 : i32
    %1 = arith.cmpi slt, %0, %c100_i32 : i32
    %2 = arith.extui %1 : i1 to i32
    return %2 : i32
  }
  func.func @limited(%arg0: i1, %arg1: i32) -> i32 {
    %c-4_i32 = arith.constant -4 : i32
    %c20_i32 = arith.constant 20 : i32
    %0 = arith.maxsi %arg1, %c-4_i32 : i32
    %1 = arith.minsi %0, %c20_i32 : i32
    %2 = scf.if %arg0 -> (i32) {
      %c-4_i32_0 = arith.constant -4 : i32
      %c7_i32 = arith.constant 7 : i32
      %4 = arith.maxsi %1, %c-4_i32_0 : i32
      %5 = arith.minsi %4, %c7_i32 : i32
      scf.yield %5 : i32
    } else {
      scf.yield %1 : i32
    }
    %c100_i32 = arith.constant 100 : i32
    %true = arith.constant true
    %3 = arith.extui %true : i1 to i32
    return %3 : i32
  }
}
