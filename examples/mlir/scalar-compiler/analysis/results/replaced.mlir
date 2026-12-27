module {
  func.func @edit(%arg0: i32) -> i32 {
    %0 = my.clamp %arg0 bounds(-4, 99) : i32
    %c100_i32 = arith.constant 100 : i32
    %true = arith.constant true
    %1 = arith.extui %true : i1 to i32
    return %1 : i32
  }
  func.func @swapped(%arg0: i32) -> i32 {
    %0 = my.clamp %arg0 bounds(-4, 99) : i32
    %c100_i32 = arith.constant 100 : i32
    %1 = arith.cmpi sgt, %c100_i32, %0 : i32
    %2 = arith.extui %1 : i1 to i32
    return %2 : i32
  }
  func.func @unsigned(%arg0: i32) -> i32 {
    %0 = my.clamp %arg0 bounds(-4, 99) : i32
    %c100_i32 = arith.constant 100 : i32
    %1 = arith.cmpi ult, %0, %c100_i32 : i32
    %2 = arith.extui %1 : i1 to i32
    return %2 : i32
  }
  func.func @branch(%arg0: i32) -> i32 {
    %0 = my.clamp %arg0 bounds(-4, 99) : i32
    %c100_i32 = arith.constant 100 : i32
    %true = arith.constant true
    cf.cond_br %true, ^bb1, ^bb2
  ^bb1:  // pred: ^bb0
    return %0 : i32
  ^bb2:  // pred: ^bb0
    %c-999_i32 = arith.constant -999 : i32
    return %c-999_i32 : i32
  }
}
