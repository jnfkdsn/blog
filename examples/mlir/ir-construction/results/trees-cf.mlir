module {
  func.func private @outside(i32) -> i32
  func.func @both(%arg0: i1, %arg1: i32) -> i32 {
    cf.cond_br %arg0, ^bb1, ^bb2
  ^bb1:  // pred: ^bb0
    %0 = call @outside(%arg1) : (i32) -> i32
    return %0 : i32
  ^bb2:  // pred: ^bb0
    %c1_i32 = arith.constant 1 : i32
    %1 = arith.addi %arg1, %c1_i32 : i32
    return %1 : i32
  }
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
  func.func @order(%arg0: i1, %arg1: i32) -> i32 {
    %0 = call @outside(%arg1) : (i32) -> i32
    %c1_i32 = arith.constant 1 : i32
    %1 = arith.addi %arg1, %c1_i32 : i32
    %2 = call @outside(%1) : (i32) -> i32
    %3 = arith.addi %0, %2 : i32
    return %3 : i32
  }
  func.func @same(%arg0: i1, %arg1: i32) -> i32 {
    cf.cond_br %arg0, ^bb1, ^bb2
  ^bb1:  // pred: ^bb0
    %c1_i32 = arith.constant 1 : i32
    cf.br ^bb3(%c1_i32 : i32)
  ^bb2:  // pred: ^bb0
    %c1_i32_0 = arith.constant 1 : i32
    cf.br ^bb3(%c1_i32_0 : i32)
  ^bb3(%0: i32):  // 2 preds: ^bb1, ^bb2
    return %0 : i32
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
  func.func @steps(%arg0: i1, %arg1: i32) -> i32 {
    %c0_i32 = arith.constant 0 : i32
    %c0_i32_0 = arith.constant 0 : i32
    cf.br ^bb1(%c0_i32, %c0_i32_0 : i32, i32)
  ^bb1(%0: i32, %1: i32):  // 2 preds: ^bb0, ^bb6
    %2 = call @outside(%0) : (i32) -> i32
    %3 = arith.cmpi slt, %2, %arg1 : i32
    cf.cond_br %3, ^bb2, ^bb3
  ^bb2:  // pred: ^bb1
    cf.cond_br %arg0, ^bb4, ^bb5
  ^bb3:  // pred: ^bb1
    return %1 : i32
  ^bb4:  // pred: ^bb2
    %4 = arith.addi %1, %0 : i32
    cf.br ^bb6(%4 : i32)
  ^bb5:  // pred: ^bb2
    cf.br ^bb6(%1 : i32)
  ^bb6(%5: i32):  // 2 preds: ^bb4, ^bb5
    %c1_i32 = arith.constant 1 : i32
    %6 = arith.addi %0, %c1_i32 : i32
    cf.br ^bb1(%6, %5 : i32, i32)
  }
  func.func @stop(%arg0: i1, %arg1: i32) -> i32 {
    cf.br ^bb1(%arg0 : i1)
  ^bb1(%0: i1):  // 2 preds: ^bb0, ^bb2
    cf.cond_br %0, ^bb2, ^bb3
  ^bb2:  // pred: ^bb1
    %false = arith.constant false
    %1 = call @outside(%arg1) : (i32) -> i32
    cf.br ^bb1(%false : i1)
  ^bb3:  // pred: ^bb1
    return %arg1 : i32
  }
  func.func @together(%arg0: i1, %arg1: i32) -> i32 {
    cf.cond_br %arg0, ^bb1, ^bb2
  ^bb1:  // pred: ^bb0
    %c1_i32 = arith.constant 1 : i32
    %0 = arith.addi %arg1, %c1_i32 : i32
    cf.br ^bb3(%0, %arg1 : i32, i32)
  ^bb2:  // pred: ^bb0
    %c1_i32_0 = arith.constant 1 : i32
    cf.br ^bb3(%arg1, %c1_i32_0 : i32, i32)
  ^bb3(%1: i32, %2: i32):  // 2 preds: ^bb1, ^bb2
    %3 = call @outside(%1) : (i32) -> i32
    return %2 : i32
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
