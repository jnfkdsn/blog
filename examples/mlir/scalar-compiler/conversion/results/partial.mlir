module {
  func.func @two(%arg0: i32) -> i32 {
    %c-4_i32 = arith.constant -4 : i32
    %c7_i32 = arith.constant 7 : i32
    %0 = arith.maxsi %arg0, %c-4_i32 : i32
    %1 = arith.minsi %0, %c7_i32 : i32
    %2 = "my.opaque_clamp"(%1) <{lower = 0 : i32, upper = 5 : i32}> : (i32) -> i32
    return %2 : i32
  }
}
