module {
  func.func @direct(%arg0: i32) -> i32 {
    %0 = call @advance(%arg0) : (i32) -> i32
    return %0 : i32
  }
  func.func @indirect(%arg0: i32) -> i32 {
    %f = constant @advance : (i32) -> i32
    %0 = call_indirect %f(%arg0) : (i32) -> i32
    return %0 : i32
  }
  func.func private @advance(%arg0: i32) -> i32 {
    %c1_i32 = arith.constant 1 : i32
    %0 = arith.addi %arg0, %c1_i32 : i32
    return %0 : i32
  }
  module @lib {
    func.func nested @step(%arg0: i32) -> i32 {
      return %arg0 : i32
    }
    func.func @inner(%arg0: i32) -> i32 {
      %0 = call @step(%arg0) : (i32) -> i32
      return %0 : i32
    }
  }
  func.func @mark() attributes {demo.ref = @lib::@step} {
    return
  }
}
