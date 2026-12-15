module {
  func.func private @outside(i32) -> i32
  func.func @nested(%arg0: i1, %arg1: i32) -> i32 {
    cf.cond_br %arg0, ^bb1, ^bb2
  ^bb1:  // pred: ^bb0
    %c0_i32 = arith.constant 0 : i32
    %0 = arith.cmpi sgt, %arg1, %c0_i32 : i32
    cf.cond_br %0, ^bb3, ^bb4
  ^bb2:  // pred: ^bb0
    cf.br ^bb5(%arg1 : i32)
  ^bb3:  // pred: ^bb1
    %1 = call @outside(%arg1) : (i32) -> i32
    return %1 : i32
  ^bb4:  // pred: ^bb1
    %c1_i32 = arith.constant 1 : i32
    %2 = arith.addi %arg1, %c1_i32 : i32
    cf.br ^bb5(%2 : i32)
  ^bb5(%3: i32):  // 2 preds: ^bb2, ^bb4
    %4 = call @outside(%3) : (i32) -> i32
    %c7_i32 = arith.constant 7 : i32
    %5 = call @outside(%c7_i32) : (i32) -> i32
    return %5 : i32
  }
  func.func @shadow(%arg0: i1, %arg1: i32) -> i32 {
    cf.cond_br %arg0, ^bb1, ^bb2
  ^bb1:  // pred: ^bb0
    %c1_i32 = arith.constant 1 : i32
    %0 = arith.addi %arg1, %c1_i32 : i32
    %1 = call @outside(%0) : (i32) -> i32
    cf.br ^bb3
  ^bb2:  // pred: ^bb0
    cf.br ^bb3
  ^bb3:  // 2 preds: ^bb1, ^bb2
    return %arg1 : i32
  }
  func.func @update(%arg0: i1, %arg1: i32) -> i32 {
    cf.cond_br %arg0, ^bb1, ^bb2
  ^bb1:  // pred: ^bb0
    %c1_i32 = arith.constant 1 : i32
    %0 = arith.addi %arg1, %c1_i32 : i32
    %1 = call @outside(%0) : (i32) -> i32
    cf.br ^bb3(%0 : i32)
  ^bb2:  // pred: ^bb0
    cf.br ^bb3(%arg1 : i32)
  ^bb3(%2: i32):  // 2 preds: ^bb1, ^bb2
    return %2 : i32
  }
}
