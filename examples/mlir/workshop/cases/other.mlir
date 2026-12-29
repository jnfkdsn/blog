module {
  func.func private @outside(i32) -> i32
  func.func @ws_value(%flag: i32, %x: i32) -> i32 {
    %limit = arith.constant 31 : i32
    %above = arith.cmpi sgt, %x, %limit : i32
    %result = scf.if %above -> (i32) {
      %replacement = arith.constant 31 : i32
      scf.yield %replacement : i32
    } else {
      scf.yield %x : i32
    }
    %original = func.call @outside(%x) : (i32) -> i32
    return %result : i32
  }
}
