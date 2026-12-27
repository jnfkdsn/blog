module {
  func.func @known(%arg0: i32) -> i32 {
    %c-4_i32 = arith.constant -4 : i32
    %c99_i32 = arith.constant 99 : i32
    %0 = arith.maxsi %arg0, %c-4_i32 : i32
    %1 = arith.minsi %0, %c99_i32 : i32
    %c100_i32 = arith.constant 100 : i32
    %2 = arith.cmpi slt, %1, %c100_i32 : i32
    %3 = arith.extui %2 : i1 to i32
    return %3 : i32
  }
  func.func @border(%arg0: i32) -> i32 {
    %c-4_i32 = arith.constant -4 : i32
    %c100_i32 = arith.constant 100 : i32
    %0 = arith.maxsi %arg0, %c-4_i32 : i32
    %1 = arith.minsi %0, %c100_i32 : i32
    %c100_i32_0 = arith.constant 100 : i32
    %2 = arith.cmpi slt, %1, %c100_i32_0 : i32
    %3 = arith.extui %2 : i1 to i32
    return %3 : i32
  }
}
