module {
  func.func @join(%arg0: i1, %arg1: i32) -> i32 {
    %0 = "my.scope"(%arg1, %arg0) ({
    ^bb0(%arg2: i32):
      %3 = my.clamp %arg2 bounds(-4, 7) : i32
      my.yield %3 : i32
    }) : (i32, i1) -> i32
    %c100_i32 = arith.constant 100 : i32
    %1 = arith.cmpi slt, %0, %c100_i32 : i32
    %2 = arith.extui %1 : i1 to i32
    return %2 : i32
  }
  func.func @limited(%arg0: i1, %arg1: i32) -> i32 {
    %0 = my.clamp %arg1 bounds(-4, 20) : i32
    %1 = "my.scope"(%0, %arg0) ({
    ^bb0(%arg2: i32):
      %3 = my.clamp %arg2 bounds(-4, 7) : i32
      my.yield %3 : i32
    }) : (i32, i1) -> i32
    %c100_i32 = arith.constant 100 : i32
    %true = arith.constant true
    %2 = arith.extui %true : i1 to i32
    return %2 : i32
  }
}
