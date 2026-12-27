module {
  func.func private @outside(i32) -> i32
  func.func @effect(%arg0: i1, %arg1: i32) -> i32 {
    %c99_i32 = arith.constant 99 : i32
    %c0_i32 = arith.constant 0 : i32
    %0 = arith.cmpi slt, %arg1, %c0_i32 : i32
    %1 = arith.select %0, %c0_i32, %arg1 : i32
    %2 = arith.cmpi sgt, %1, %c99_i32 : i32
    %3 = arith.select %2, %c99_i32, %1 : i32
    scf.if %2 {
      %4 = func.call @outside(%1) : (i32) -> i32
    }
    return %3 : i32
  }
}
