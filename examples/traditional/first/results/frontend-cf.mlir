module {
  func.func private @outside(i32) -> i32
  func.func @choose(%arg0: i1, %arg1: i32) -> i32 {
    cf.cond_br %arg0, ^bb1, ^bb2
  ^bb1:  // pred: ^bb0
    %c1_i32 = arith.constant 1 : i32
    %0 = arith.addi %arg1, %c1_i32 : i32
    cf.br ^bb3(%0 : i32)
  ^bb2:  // pred: ^bb0
    cf.br ^bb3(%arg1 : i32)
  ^bb3(%1: i32):  // 2 preds: ^bb1, ^bb2
    return %1 : i32
  }
  func.func @count(%arg0: i1, %arg1: i32) -> i32 {
    %c0_i32 = arith.constant 0 : i32
    cf.br ^bb1(%arg1, %c0_i32 : i32, i32)
  ^bb1(%0: i32, %1: i32):  // 2 preds: ^bb0, ^bb2
    %c3_i32 = arith.constant 3 : i32
    %2 = arith.cmpi slt, %1, %c3_i32 : i32
    cf.cond_br %2, ^bb2, ^bb3
  ^bb2:  // pred: ^bb1
    %c1_i32 = arith.constant 1 : i32
    %3 = arith.addi %0, %c1_i32 : i32
    %c1_i32_0 = arith.constant 1 : i32
    %4 = arith.addi %1, %c1_i32_0 : i32
    cf.br ^bb1(%3, %4 : i32, i32)
  ^bb3:  // pred: ^bb1
    return %0 : i32
  }
  func.func @early(%arg0: i1, %arg1: i32) -> i32 {
    cf.cond_br %arg0, ^bb1, ^bb2
  ^bb1:  // pred: ^bb0
    return %arg1 : i32
  ^bb2:  // pred: ^bb0
    %0 = call @outside(%arg1) : (i32) -> i32
    return %0 : i32
  }
  func.func @shadow(%arg0: i1, %arg1: i32) -> i32 {
    cf.cond_br %arg0, ^bb1, ^bb2
  ^bb1:  // pred: ^bb0
    %c7_i32 = arith.constant 7 : i32
    %0 = call @outside(%c7_i32) : (i32) -> i32
    cf.br ^bb3
  ^bb2:  // pred: ^bb0
    cf.br ^bb3
  ^bb3:  // 2 preds: ^bb1, ^bb2
    return %arg1 : i32
  }
  func.func @update(%arg0: i1, %arg1: i32) -> i32 {
    cf.cond_br %arg0, ^bb1, ^bb2
  ^bb1:  // pred: ^bb0
    %c7_i32 = arith.constant 7 : i32
    %0 = call @outside(%c7_i32) : (i32) -> i32
    cf.br ^bb3(%c7_i32 : i32)
  ^bb2:  // pred: ^bb0
    cf.br ^bb3(%arg1 : i32)
  ^bb3(%1: i32):  // 2 preds: ^bb1, ^bb2
    return %1 : i32
  }
}
