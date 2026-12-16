module {
  func.func @local(%arg0: i1, %arg1: i32) -> i32 {
    %c1_i32 = arith.constant 1 : i32
    cf.br ^bb1
  ^bb1:  // pred: ^bb0
    cf.cond_br %arg0, ^bb2, ^bb3
  ^bb2:  // pred: ^bb1
    %0 = arith.addi %arg1, %c1_i32 : i32
    cf.br ^bb4(%0 : i32)
  ^bb3:  // pred: ^bb1
    %1 = arith.subi %arg1, %c1_i32 : i32
    cf.br ^bb4(%1 : i32)
  ^bb4(%2: i32):  // 2 preds: ^bb2, ^bb3
    return %2 : i32
  }
  func.func @by_tag(%arg0: index, %arg1: i32) -> i32 {
    %0 = arith.index_cast %arg0 : index to i32
    cf.switch %0 : i32, [
      default: ^bb3,
      0: ^bb1,
      2: ^bb2
    ]
  ^bb1:  // pred: ^bb0
    cf.br ^bb4(%arg1 : i32)
  ^bb2:  // pred: ^bb0
    %1 = arith.addi %arg1, %arg1 : i32
    cf.br ^bb4(%1 : i32)
  ^bb3:  // pred: ^bb0
    %c1_i32 = arith.constant 1 : i32
    %2 = arith.subi %arg1, %c1_i32 : i32
    cf.br ^bb4(%2 : i32)
  ^bb4(%3: i32):  // 3 preds: ^bb1, ^bb2, ^bb3
    return %3 : i32
  }
}
