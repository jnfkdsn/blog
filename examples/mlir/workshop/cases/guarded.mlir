module {
  func.func private @outside(i32) -> i32
  func.func @ws_value(%flag: i32, %x: i32) -> i32 {
    %zero = arith.constant 0 : i32
    %active = arith.cmpi ne, %flag, %zero : i32
    %v = scf.if %active -> (i32) {
      %k = arith.constant 31 : i32
      %above = arith.cmpi sgt, %x, %k : i32
      %result = scf.if %above -> (i32) {
        scf.yield %k : i32
      } else {
        scf.yield %x : i32
      }
      scf.yield %result : i32
    } else {
      %seen = func.call @outside(%x) : (i32) -> i32
      scf.yield %x : i32
    }
    return %v : i32
  }
}
