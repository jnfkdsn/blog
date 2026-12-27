module {
  func.func private @outside(i32) -> i32
  func.func @decide(%arg0: i1, %arg1: i32) -> i32 {
    %0 = call @outside(%arg1) : (i32) -> i32
    %1 = my.clamp %0 bounds(0, 99) : i32
    %2 = scf.if %arg0 -> (i32) {
      %4 = func.call @outside(%1) : (i32) -> i32
      %5 = my.clamp %4 bounds(0, 7) : i32
      scf.yield %5 : i32
    } else {
      scf.yield %1 : i32
    }
    %3 = call @outside(%2) : (i32) -> i32
    return %3 : i32
  }
}
