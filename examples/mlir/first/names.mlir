module {
  func.func @direct(%x: i32) -> i32 {
    %r = func.call @step(%x) : (i32) -> i32
    return %r : i32
  }
  func.func @indirect(%x: i32) -> i32 {
    %f = func.constant @step : (i32) -> i32
    %r = func.call_indirect %f(%x)
      : (i32) -> i32
    return %r : i32
  }
  func.func private @step(%x: i32) -> i32 {
    %one = arith.constant 1 : i32
    %y = arith.addi %x, %one : i32
    return %y : i32
  }
  module @lib {
    func.func nested @step(%x: i32) -> i32 {
      return %x : i32
    }
    func.func @inner(%x: i32) -> i32 {
      %r = func.call @step(%x) : (i32) -> i32
      return %r : i32
    }
  }
  func.func @mark()
      attributes {demo.ref = @lib::@step} {
    return
  }
}
