module {
  func.func @carry(%arg0: index, %arg1: i32) -> i32 {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %0 = scf.for %arg2 = %c0 to %arg0 step %c1 iter_args(%arg3 = %arg1) -> (i32) {
      %3 = my.clamp %arg3 bounds(-4, 7) : i32
      scf.yield %3 : i32
    }
    %c100_i32 = arith.constant 100 : i32
    %1 = arith.cmpi slt, %0, %c100_i32 : i32
    %2 = arith.extui %1 : i1 to i32
    return %2 : i32
  }
  func.func @seeded(%arg0: index, %arg1: i32) -> i32 {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %0 = my.clamp %arg1 bounds(-4, 20) : i32
    %1 = scf.for %arg2 = %c0 to %arg0 step %c1 iter_args(%arg3 = %0) -> (i32) {
      %3 = my.clamp %arg3 bounds(-4, 7) : i32
      scf.yield %3 : i32
    }
    %c100_i32 = arith.constant 100 : i32
    %true = arith.constant true
    %2 = arith.extui %true : i1 to i32
    return %2 : i32
  }
  func.func @late(%arg0: i1, %arg1: i32) -> i32 {
    %c20_i32 = arith.constant 20 : i32
    cf.br ^bb1(%c20_i32, %arg0 : i32, i1)
  ^bb1(%0: i32, %1: i1):  // 2 preds: ^bb0, ^bb2
    %c100_i32 = arith.constant 100 : i32
    %2 = arith.cmpi slt, %0, %c100_i32 : i32
    cf.cond_br %1, ^bb2, ^bb3
  ^bb2:  // pred: ^bb1
    %c120_i32 = arith.constant 120 : i32
    %false = arith.constant false
    cf.br ^bb1(%c120_i32, %false : i32, i1)
  ^bb3:  // pred: ^bb1
    %3 = arith.extui %2 : i1 to i32
    return %3 : i32
  }
}
