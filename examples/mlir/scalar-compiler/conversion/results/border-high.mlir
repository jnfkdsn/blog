module {
  func.func private @outside(i32) -> i32
  func.func @decide(%arg0: i1, %arg1: i32) -> i32 {
    %c404_i32 = arith.constant 404 : i32
    %c100_i32 = arith.constant 100 : i32
    %0 = call @outside(%arg1) : (i32) -> i32
    %1 = my.clamp %0 bounds(0, 100) : i32
    %2 = scf.if %arg0 -> (i32) {
      %5 = func.call @outside(%1) : (i32) -> i32
      %6 = my.clamp %5 bounds(0, 7) : i32
      scf.yield %6 : i32
    } else {
      scf.yield %1 : i32
    }
    %3 = arith.cmpi slt, %2, %c100_i32 : i32
    %4 = scf.if %3 -> (i32) {
      %5 = func.call @outside(%2) : (i32) -> i32
      scf.yield %5 : i32
    } else {
      %5 = func.call @outside(%c404_i32) : (i32) -> i32
      scf.yield %2 : i32
    }
    return %4 : i32
  }
}
