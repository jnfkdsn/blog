module {
  func.func @blocks(%arg0: i1, %arg1: i32) -> i32 {
    %0 = my.clamp %arg1 bounds(-4, 20) : i32
    cf.cond_br %arg0, ^bb1, ^bb2
  ^bb1:  // pred: ^bb0
    %1 = my.clamp %0 bounds(-4, 7) : i32
    cf.br ^bb3(%1 : i32)
  ^bb2:  // pred: ^bb0
    cf.br ^bb3(%0 : i32)
  ^bb3(%2: i32):  // 2 preds: ^bb1, ^bb2
    %c100_i32 = arith.constant 100 : i32
    %true = arith.constant true
    %3 = arith.extui %true : i1 to i32
    return %3 : i32
  }
  func.func @regions(%arg0: i1, %arg1: i32) -> i32 {
    %0 = my.clamp %arg1 bounds(-4, 20) : i32
    %1 = scf.if %arg0 -> (i32) {
      %3 = my.clamp %0 bounds(-4, 7) : i32
      scf.yield %3 : i32
    } else {
      scf.yield %0 : i32
    }
    %c100_i32 = arith.constant 100 : i32
    %true = arith.constant true
    %2 = arith.extui %true : i1 to i32
    return %2 : i32
  }
  func.func @dead(%arg0: i32) -> i32 {
    %true = arith.constant true
    cf.cond_br %true, ^bb1, ^bb2
  ^bb1:  // pred: ^bb0
    %c7_i32 = arith.constant 7 : i32
    cf.br ^bb3(%c7_i32 : i32)
  ^bb2:  // pred: ^bb0
    cf.br ^bb3(%arg0 : i32)
  ^bb3(%0: i32):  // 2 preds: ^bb1, ^bb2
    %c100_i32 = arith.constant 100 : i32
    %true_0 = arith.constant true
    %1 = arith.extui %true_0 : i1 to i32
    return %1 : i32
  }
  func.func @parallel(%arg0: i32) -> i32 {
    %true = arith.constant true
    %c7_i32 = arith.constant 7 : i32
    cf.cond_br %true, ^bb1(%c7_i32 : i32), ^bb1(%arg0 : i32)
  ^bb1(%0: i32):  // 2 preds: ^bb0, ^bb0
    %c100_i32 = arith.constant 100 : i32
    %1 = arith.cmpi slt, %0, %c100_i32 : i32
    %2 = arith.extui %1 : i1 to i32
    return %2 : i32
  }
}
