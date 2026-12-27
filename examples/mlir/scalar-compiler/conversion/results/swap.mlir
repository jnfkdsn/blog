module {
  func.func private @route(%arg0: i1, %arg1: i32, %arg2: i32, %arg3: i32) -> (i32, i32, i32) {
    cf.cond_br %arg0, ^bb1, ^bb2
  ^bb1:  // pred: ^bb0
    cf.br ^bb3(%arg1, %arg2, %arg3 : i32, i32, i32)
  ^bb2:  // pred: ^bb0
    %c7_i32 = arith.constant 7 : i32
    %c3_i32 = arith.constant 3 : i32
    cf.br ^bb3(%c3_i32, %c7_i32, %arg3 : i32, i32, i32)
  ^bb3(%0: i32, %1: i32, %2: i32):  // 2 preds: ^bb1, ^bb2
    return %0, %1, %2 : i32, i32, i32
  }
  func.func @probe(%arg0: i1, %arg1: i32) -> i32 {
    %c22_i32 = arith.constant 22 : i32
    %c5_i32 = arith.constant 5 : i32
    %0:3 = call @route(%arg0, %c22_i32, %arg1, %c5_i32) : (i1, i32, i32, i32) -> (i32, i32, i32)
    %1 = arith.subi %0#0, %0#1 : i32
    %2 = arith.addi %0#0, %0#1 : i32
    %3 = call @outside(%2) : (i32) -> i32
    %4 = call @outside(%0#2) : (i32) -> i32
    return %1 : i32
  }
  func.func private @outside(i32) -> i32
}
