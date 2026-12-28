func.func @sum() -> i32 {
  %lo = arith.constant 0 : index
  %hi = arith.constant 4 : index
  %one = arith.constant 1 : index
  %d = arith.constant 5 : i32
  %s = scf.parallel (%i) = (%lo) to (%hi) step (%one) init (%d) -> i32 {
    %item = arith.index_cast %i : index to i32
    scf.reduce(%item : i32) {
    ^bb0(%a: i32, %b: i32):
      %v = arith.addi %a, %b : i32
      scf.reduce.return %v : i32
    }
  }
  return %s : i32
}
