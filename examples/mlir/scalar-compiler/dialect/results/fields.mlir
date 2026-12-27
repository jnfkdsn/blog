module {
  func.func @duplicate(%arg0: i32) -> i1 {
    %0 = my.clamp %arg0 bounds(-4, 99) : i32
    %c100_i32 = arith.constant 100 : i32
    %1 = arith.cmpi slt, %0, %c100_i32 : i32
    return %1 : i1
  }
  func.func @generic(%arg0: i32) -> i32 {
    %0 = my.clamp %arg0 bounds(-4, 100) : i32
    return %0 : i32
  }
  func.func @split(%arg0: i32, %arg1: i32, %arg2: i32) -> (i32, i32) {
    %0 = my.weighted_sum inputs(%arg0) weights(%arg1) seed %arg2
    %1 = my.weighted_sum inputs(%arg0) weights(%arg1)
    return %0, %1 : i32, i32
  }
}
