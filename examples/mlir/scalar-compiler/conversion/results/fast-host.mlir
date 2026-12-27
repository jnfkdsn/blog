module {
  func.func private @outside(i32) -> i32
  func.func @decide(%arg0: i1, %arg1: i32) -> i32 {
    %0 = call @outside(%arg1) : (i32) -> i32
    %c0_i32 = arith.constant 0 : i32
    %c99_i32 = arith.constant 99 : i32
    %1 = arith.maxsi %0, %c0_i32 : i32
    %2 = arith.minsi %1, %c99_i32 : i32
    cf.cond_br %arg0, ^bb1, ^bb2
  ^bb1:  // pred: ^bb0
    %3 = call @outside(%2) : (i32) -> i32
    %c0_i32_0 = arith.constant 0 : i32
    %c7_i32 = arith.constant 7 : i32
    %4 = arith.maxsi %3, %c0_i32_0 : i32
    %5 = arith.minsi %4, %c7_i32 : i32
    cf.br ^bb3(%5 : i32)
  ^bb2:  // pred: ^bb0
    cf.br ^bb3(%2 : i32)
  ^bb3(%6: i32):  // 2 preds: ^bb1, ^bb2
    cf.br ^bb4
  ^bb4:  // pred: ^bb3
    %7 = call @outside(%6) : (i32) -> i32
    return %7 : i32
  }

  func.func @host_decide(%flag: i32, %x: i32) -> i32 {
    %z = arith.constant 0 : i32
    %c = arith.cmpi ne, %flag, %z : i32
    %y = func.call @decide(%c, %x) : (i1, i32) -> i32
    return %y : i32
  }
}
