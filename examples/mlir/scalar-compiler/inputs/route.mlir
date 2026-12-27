func.func private @outside(i32) -> i32
func.func @route(%c: i1, %x: i32) -> i32 {
  %one = arith.constant 1 : i32
  %u, %v = scf.if %c -> (i32, i32) {
    %p = arith.addi %x, %one : i32
    %t = func.call @outside(%p) : (i32) -> i32
    scf.yield %x, %p : i32, i32
  } else {
    %q = arith.subi %x, %one : i32
    scf.yield %x, %q : i32, i32
  }
  %r = arith.addi %u, %v : i32
  return %r : i32
}
