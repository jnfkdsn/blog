module {
  func.func @split(%arg0: i32) -> i32 {
    %0 = my.clamp %arg0 bounds(-4, 99) : i32
    %c100_i32 = arith.constant 100 : i32
    %c7_i32 = arith.constant 7 : i32
    %c120_i32 = arith.constant 120 : i32
    %true = arith.constant true
    cf.cond_br %true, ^bb1, ^bb2
  ^bb1:  // pred: ^bb0
    cf.br ^bb3(%c7_i32 : i32)
  ^bb2:  // pred: ^bb0
    cf.br ^bb3(%c120_i32 : i32)
  ^bb3(%1: i32):  // 2 preds: ^bb1, ^bb2
    %true_0 = arith.constant true
    %2 = arith.extui %true_0 : i1 to i32
    return %2 : i32
  }
  func.func @parallel(%arg0: i32) -> i32 {
    %0 = my.clamp %arg0 bounds(-4, 99) : i32
    %c100_i32 = arith.constant 100 : i32
    %c7_i32 = arith.constant 7 : i32
    %c120_i32 = arith.constant 120 : i32
    %true = arith.constant true
    cf.cond_br %true, ^bb1(%c7_i32 : i32), ^bb1(%c120_i32 : i32)
  ^bb1(%1: i32):  // 2 preds: ^bb0, ^bb0
    %2 = arith.cmpi slt, %1, %c100_i32 : i32
    %3 = arith.extui %2 : i1 to i32
    return %3 : i32
  }
}
