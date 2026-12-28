module {
  func.func @width(%arg0: index) -> index {
    %c1 = arith.constant 1 : index
    %0 = arith.addi %arg0, %c1 : index
    return %0 : index
  }
  func.func @tiles(%arg0: i32) -> i32 {
    %c4_i32 = arith.constant 4 : i32
    %c0_i32 = arith.constant 0 : i32
    %0 = arith.cmpi eq, %arg0, %c0_i32 : i32
    %c1_i32 = arith.constant 1 : i32
    %1 = arith.subi %arg0, %c1_i32 : i32
    %2 = arith.divui %1, %c4_i32 : i32
    %3 = arith.addi %2, %c1_i32 : i32
    %4 = arith.select %0, %c0_i32, %3 : i32
    return %4 : i32
  }
  func.func @naive(%arg0: i32) -> i32 {
    %c4_i32 = arith.constant 4 : i32
    %c3_i32 = arith.constant 3 : i32
    %0 = arith.addi %arg0, %c3_i32 : i32
    %1 = arith.divui %0, %c4_i32 : i32
    return %1 : i32
  }
  func.func @cover(%arg0: index) -> index {
    %c0 = arith.constant 0 : index
    %c4 = arith.constant 4 : index
    cf.br ^bb1(%c0, %c0 : index, index)
  ^bb1(%0: index, %1: index):  // 2 preds: ^bb0, ^bb2
    %2 = arith.cmpi slt, %0, %arg0 : index
    cf.cond_br %2, ^bb2, ^bb3
  ^bb2:  // pred: ^bb1
    %3 = arith.subi %arg0, %0 : index
    %4 = arith.cmpi ult, %3, %c4 : index
    %5 = arith.select %4, %3, %c4 : index
    %6 = arith.addi %1, %5 : index
    %7 = arith.addi %0, %c4 : index
    cf.br ^bb1(%7, %6 : index, index)
  ^bb3:  // pred: ^bb1
    return %1 : index
  }
  func.func @signed(%arg0: i32) -> i1 {
    %c1_i32 = arith.constant 1 : i32
    %0 = arith.cmpi slt, %arg0, %c1_i32 : i32
    return %0 : i1
  }
  func.func @unsigned(%arg0: i32) -> i1 {
    %c1_i32 = arith.constant 1 : i32
    %0 = arith.cmpi ult, %arg0, %c1_i32 : i32
    return %0 : i1
  }
}
