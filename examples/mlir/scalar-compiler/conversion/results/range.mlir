module {
  func.func private @relay(%arg0: i1, %arg1: i32) -> i32 {
    cf.cond_br %arg0, ^bb1, ^bb2
  ^bb1:  // pred: ^bb0
    cf.br ^bb3(%arg1 : i32)
  ^bb2:  // pred: ^bb0
    %c2_i32 = arith.constant 2 : i32
    %c-4_i32 = arith.constant -4 : i32
    %c7_i32 = arith.constant 7 : i32
    %0 = arith.maxsi %c2_i32, %c-4_i32 : i32
    %1 = arith.minsi %0, %c7_i32 : i32
    cf.br ^bb3(%1 : i32)
  ^bb3(%2: i32):  // 2 preds: ^bb1, ^bb2
    return %2 : i32
  }
  func.func @choose(%arg0: i1, %arg1: i32) -> i32 {
    %c-4_i32 = arith.constant -4 : i32
    %c7_i32 = arith.constant 7 : i32
    %0 = arith.maxsi %arg1, %c-4_i32 : i32
    %1 = arith.minsi %0, %c7_i32 : i32
    %2 = call @relay(%arg0, %1) : (i1, i32) -> i32
    return %2 : i32
  }
  func.func @pick(%arg0: i1, %arg1: i32) -> i32 {
    %c-4_i32 = arith.constant -4 : i32
    %c7_i32 = arith.constant 7 : i32
    %0 = arith.maxsi %arg1, %c-4_i32 : i32
    %1 = arith.minsi %0, %c7_i32 : i32
    %2 = scf.if %arg0 -> (i32) {
      scf.yield %1 : i32
    } else {
      %c2_i32 = arith.constant 2 : i32
      %c-4_i32_0 = arith.constant -4 : i32
      %c7_i32_1 = arith.constant 7 : i32
      %3 = arith.maxsi %c2_i32, %c-4_i32_0 : i32
      %4 = arith.minsi %3, %c7_i32_1 : i32
      scf.yield %4 : i32
    }
    return %2 : i32
  }
}
