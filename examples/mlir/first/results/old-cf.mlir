module {
  func.func @positive(%arg0: memref<?xi32>) -> i32 attributes {llvm.emit_c_interface} {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %dim = memref.dim %arg0, %c0 : memref<?xi32>
    %c0_i32 = arith.constant 0 : i32
    cf.br ^bb1(%c0, %c0_i32 : index, i32)
  ^bb1(%0: index, %1: i32):  // 2 preds: ^bb0, ^bb6
    %2 = arith.cmpi slt, %0, %dim : index
    cf.cond_br %2, ^bb2, ^bb7
  ^bb2:  // pred: ^bb1
    %3 = memref.load %arg0[%0] : memref<?xi32>
    %4 = arith.cmpi sgt, %3, %c0_i32 : i32
    cf.cond_br %4, ^bb3, ^bb4
  ^bb3:  // pred: ^bb2
    %5 = arith.addi %1, %3 : i32
    cf.br ^bb5(%5 : i32)
  ^bb4:  // pred: ^bb2
    cf.br ^bb5(%1 : i32)
  ^bb5(%6: i32):  // 2 preds: ^bb3, ^bb4
    cf.br ^bb6
  ^bb6:  // pred: ^bb5
    %7 = arith.addi %0, %c1 : index
    cf.br ^bb1(%7, %1 : index, i32)
  ^bb7:  // pred: ^bb1
    return %1 : i32
  }
  func.func @first_square(%arg0: i64) -> i64 {
    %c0_i32 = arith.constant 0 : i32
    %c1_i32 = arith.constant 1 : i32
    cf.br ^bb1(%c0_i32 : i32)
  ^bb1(%0: i32):  // 2 preds: ^bb0, ^bb2
    %1 = arith.extsi %0 : i32 to i64
    %2 = arith.muli %1, %1 : i64
    %3 = arith.cmpi slt, %2, %arg0 : i64
    cf.cond_br %3, ^bb2(%0, %2 : i32, i64), ^bb3
  ^bb2(%4: i32, %5: i64):  // pred: ^bb1
    %6 = arith.addi %4, %c1_i32 : i32
    cf.br ^bb1(%6 : i32)
  ^bb3:  // pred: ^bb1
    return %2 : i64
  }
}
