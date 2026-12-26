module {
  func.func private @outside(i32) -> i32
  func.func @right99(%arg0: i32) -> i1 {
    %c99_i32 = arith.constant 99 : i32
    %0 = arith.minsi %arg0, %c99_i32 : i32
    %c100_i32 = arith.constant 100 : i32
    %true = arith.constant true
    return %true : i1
  }
  func.func @left99(%arg0: i32) -> i1 {
    %c99_i32 = arith.constant 99 : i32
    %0 = arith.minsi %c99_i32, %arg0 : i32
    %c100_i32 = arith.constant 100 : i32
    %true = arith.constant true
    return %true : i1
  }
  func.func @left100(%arg0: i32) -> i1 {
    %c100_i32 = arith.constant 100 : i32
    %0 = arith.minsi %c100_i32, %arg0 : i32
    %1 = arith.cmpi slt, %0, %c100_i32 : i32
    return %1 : i1
  }
  func.func @through_join(%arg0: i32, %arg1: i1) -> i1 {
    %c7_i32 = arith.constant 7 : i32
    %c99_i32 = arith.constant 99 : i32
    cf.cond_br %arg1, ^bb1, ^bb2
  ^bb1:  // pred: ^bb0
    cf.br ^bb3(%c7_i32 : i32)
  ^bb2:  // pred: ^bb0
    cf.br ^bb3(%c99_i32 : i32)
  ^bb3(%0: i32):  // 2 preds: ^bb1, ^bb2
    %1 = arith.minsi %arg0, %0 : i32
    %c100_i32 = arith.constant 100 : i32
    %true = arith.constant true
    return %true : i1
  }
  func.func @correlated(%arg0: i1) -> i1 {
    %c99_i32 = arith.constant 99 : i32
    %c100_i32 = arith.constant 100 : i32
    cf.cond_br %arg0, ^bb1, ^bb2
  ^bb1:  // pred: ^bb0
    cf.br ^bb3(%c99_i32, %c100_i32 : i32, i32)
  ^bb2:  // pred: ^bb0
    cf.br ^bb3(%c100_i32, %c99_i32 : i32, i32)
  ^bb3(%0: i32, %1: i32):  // 2 preds: ^bb1, ^bb2
    %2 = arith.minsi %0, %1 : i32
    %3 = arith.cmpi slt, %2, %c100_i32 : i32
    return %3 : i1
  }
  func.func @before_join(%arg0: i1) -> i1 {
    %c99_i32 = arith.constant 99 : i32
    %c100_i32 = arith.constant 100 : i32
    cf.cond_br %arg0, ^bb1, ^bb2
  ^bb1:  // pred: ^bb0
    %0 = arith.minsi %c99_i32, %c100_i32 : i32
    cf.br ^bb3(%0 : i32)
  ^bb2:  // pred: ^bb0
    %1 = arith.minsi %c100_i32, %c99_i32 : i32
    cf.br ^bb3(%1 : i32)
  ^bb3(%2: i32):  // 2 preds: ^bb1, ^bb2
    %true = arith.constant true
    return %true : i1
  }
}
