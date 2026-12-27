module {
  func.func @siblings(%arg0: i32, %arg1: i32, %arg2: i32) -> i32 {
    %0 = arith.trunci %arg0 : i32 to i1
    cf.cond_br %0, ^bb1, ^bb2
  ^bb1:  // pred: ^bb0
    %1 = arith.divsi %arg1, %arg2 : i32
    return %1 : i32
  ^bb2:  // pred: ^bb0
    %2 = arith.divsi %arg1, %arg2 : i32
    return %2 : i32
  }
  func.func @dominating(%arg0: i32, %arg1: i32, %arg2: i32) -> i32 {
    %0 = arith.divsi %arg1, %arg2 : i32
    %1 = arith.trunci %arg0 : i32 to i1
    cf.cond_br %1, ^bb1, ^bb2
  ^bb1:  // pred: ^bb0
    return %0 : i32
  ^bb2:  // pred: ^bb0
    return %0 : i32
  }
  func.func @discard(%arg0: memref<2xi32>, %arg1: i1, %arg2: i32) {
    %c0 = arith.constant 0 : index
    scf.if %arg1 {
      memref.store %arg2, %arg0[%c0] : memref<2xi32>
    }
    return
  }
}
