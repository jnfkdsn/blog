module {
  func.func @edit(%arg0: i32) -> i32 {
    %c1_i32 = arith.constant 1 : i32
    return %c1_i32 : i32
  }
  func.func @swapped(%arg0: i32) -> i32 {
    %c100_i32 = arith.constant 100 : i32
    %0 = my.clamp %arg0 bounds(-4, 99) : i32
    %1 = arith.cmpi slt, %0, %c100_i32 : i32
    %2 = arith.extui %1 : i1 to i32
    return %2 : i32
  }
  func.func @unsigned(%arg0: i32) -> i32 {
    %c100_i32 = arith.constant 100 : i32
    %0 = my.clamp %arg0 bounds(-4, 99) : i32
    %1 = arith.cmpi ult, %0, %c100_i32 : i32
    %2 = arith.extui %1 : i1 to i32
    return %2 : i32
  }
  func.func @branch(%arg0: i32) -> i32 {
    %0 = my.clamp %arg0 bounds(-4, 99) : i32
    return %0 : i32
  }
}
