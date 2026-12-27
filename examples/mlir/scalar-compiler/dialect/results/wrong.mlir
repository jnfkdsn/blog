module {
  func.func @known(%arg0: i32) -> i32 {
    %0 = "my.opaque_clamp"(%arg0) <{lower = -4 : i32, upper = 99 : i32}> : (i32) -> i32
    %c100_i32 = arith.constant 100 : i32
    %true = arith.constant true
    %1 = arith.extui %true : i1 to i32
    return %1 : i32
  }
  func.func @border(%arg0: i32) -> i32 {
    %0 = "my.opaque_clamp"(%arg0) <{lower = -4 : i32, upper = 100 : i32}> : (i32) -> i32
    %c100_i32 = arith.constant 100 : i32
    %true = arith.constant true
    %1 = arith.extui %true : i1 to i32
    return %1 : i32
  }
}
