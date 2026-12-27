module {
  func.func private @outside(i32) -> i32
  func.func @decide(%arg0: i1, %arg1: i32) -> i32 {
    %0 = call @outside(%arg1) : (i32) -> i32
    %c0_i32 = arith.constant 0 : i32
    %1 = arith.cmpi slt, %0, %c0_i32 : i32
    %2 = scf.if %1 -> (i32) {
      %c0_i32_0 = arith.constant 0 : i32
      scf.yield %c0_i32_0 : i32
    } else {
      scf.yield %0 : i32
    }
    %c99_i32 = arith.constant 99 : i32
    %3 = arith.cmpi sgt, %2, %c99_i32 : i32
    %4 = scf.if %3 -> (i32) {
      %c99_i32_0 = arith.constant 99 : i32
      scf.yield %c99_i32_0 : i32
    } else {
      scf.yield %2 : i32
    }
    %5 = scf.if %arg0 -> (i32) {
      %8 = func.call @outside(%4) : (i32) -> i32
      %c0_i32_0 = arith.constant 0 : i32
      %9 = arith.cmpi slt, %8, %c0_i32_0 : i32
      %10 = scf.if %9 -> (i32) {
        %c0_i32_1 = arith.constant 0 : i32
        scf.yield %c0_i32_1 : i32
      } else {
        scf.yield %8 : i32
      }
      %c7_i32 = arith.constant 7 : i32
      %11 = arith.cmpi sgt, %10, %c7_i32 : i32
      %12 = scf.if %11 -> (i32) {
        %c7_i32_1 = arith.constant 7 : i32
        scf.yield %c7_i32_1 : i32
      } else {
        scf.yield %10 : i32
      }
      scf.yield %12 : i32
    } else {
      scf.yield %4 : i32
    }
    %c100_i32 = arith.constant 100 : i32
    %6 = arith.cmpi slt, %5, %c100_i32 : i32
    %7 = scf.if %6 -> (i32) {
      %8 = func.call @outside(%5) : (i32) -> i32
      scf.yield %8 : i32
    } else {
      %c404_i32 = arith.constant 404 : i32
      %8 = func.call @outside(%c404_i32) : (i32) -> i32
      scf.yield %5 : i32
    }
    return %7 : i32
  }
}
