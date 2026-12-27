module {
  func.func private @clip99(i32) -> i32
  func.func private @clip100(i32) -> i32
  func.func @known(%arg0: i32) -> i32 {
    %0 = call @clip99(%arg0) : (i32) -> i32
    %c100_i32 = arith.constant 100 : i32
    %1 = arith.cmpi slt, %0, %c100_i32 : i32
    %2 = arith.extui %1 : i1 to i32
    return %2 : i32
  }
  func.func @border(%arg0: i32) -> i32 {
    %0 = call @clip100(%arg0) : (i32) -> i32
    %c100_i32 = arith.constant 100 : i32
    %1 = arith.cmpi slt, %0, %c100_i32 : i32
    %2 = arith.extui %1 : i1 to i32
    return %2 : i32
  }
}
