// mlir-opt 20.1.8 --sccp regions.mlir
module {
  func.func @same(%c: i1) -> i32 {
    %a = arith.constant 7 : i32
    %one = arith.constant 1 : i32
    %x = scf.if %c -> i32 {
      scf.yield %a : i32
    } else {
      scf.yield %a : i32
    }
    %r = arith.andi %x, %one : i32
    return %r : i32
  }
  func.func @odd(%c: i1) -> i32 {
    %a = arith.constant 7 : i32
    %b = arith.constant 9 : i32
    %one = arith.constant 1 : i32
    %x = scf.if %c -> i32 {
      scf.yield %a : i32
    } else {
      scf.yield %b : i32
    }
    %r = arith.andi %x, %one : i32
    return %r : i32
  }
  func.func @mixed(%c: i1) -> i32 {
    %a = arith.constant 7 : i32
    %b = arith.constant 8 : i32
    %one = arith.constant 1 : i32
    %x = scf.if %c -> i32 {
      scf.yield %a : i32
    } else {
      scf.yield %b : i32
    }
    %r = arith.andi %x, %one : i32
    return %r : i32
  }
  func.func @inside(%c: i1) -> i32 {
    %a = arith.constant 7 : i32
    %b = arith.constant 9 : i32
    %one = arith.constant 1 : i32
    %x = scf.if %c -> i32 {
      %p = arith.andi %a, %one : i32
      scf.yield %p : i32
    } else {
      %q = arith.andi %b, %one : i32
      scf.yield %q : i32
    }
    return %x : i32
  }
}
