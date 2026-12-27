module {
  func.func @known(%arg0: i32) -> i32 {
    %0 = "my.opaque_clamp"(%arg0) <{lower = -4 : i32, upper = 99 : i32}> : (i32) -> i32
    %c100_i32 = arith.constant 100 : i32
    %1 = arith.cmpi slt, %0, %c100_i32 : i32
    %2 = arith.extui %1 : i1 to i32
    return %2 : i32
  }
  func.func @border(%arg0: i32) -> i32 {
    %0 = "my.opaque_clamp"(%arg0) <{lower = -4 : i32, upper = 100 : i32}> : (i32) -> i32
    %c100_i32 = arith.constant 100 : i32
    %1 = arith.cmpi slt, %0, %c100_i32 : i32
    %2 = arith.extui %1 : i1 to i32
    return %2 : i32
  }
}
