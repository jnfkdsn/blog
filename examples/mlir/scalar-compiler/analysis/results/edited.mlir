module {
  func.func @choose(%arg0: i1, %arg1: i32) -> i32 {
    %c1_i32 = arith.constant 1 : i32
    cf.cond_br %arg0, ^bb1, ^bb2
  ^bb1:  // pred: ^bb0
    %0 = arith.addi %arg1, %c1_i32 : i32
    cf.br ^bb3(%0 : i32)
  ^bb2:  // pred: ^bb0
    cf.br ^bb3(%c1_i32 : i32)
  ^bb3(%1: i32):  // 2 preds: ^bb1, ^bb2
    %2 = arith.addi %1, %1 : i32
    return %2 : i32
  }
}
