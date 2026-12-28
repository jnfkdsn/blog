// All loops in this file have a positive constant step.
func.func @width(%x: index) -> index {
  %c = arith.constant 1 : index
  %r = arith.addi %x, %c : index
  return %r : index
}
func.func @tiles(%n: i32) -> i32 {
  %d = arith.constant 4 : i32
  %count = arith.ceildivui %n, %d : i32
  return %count : i32
}
func.func @naive(%n: i32) -> i32 {
  %d = arith.constant 4 : i32
  %c3 = arith.constant 3 : i32
  %t = arith.addi %n, %c3 : i32
  %count = arith.divui %t, %d : i32
  return %count : i32
}
func.func @cover(%n: index) -> index {
  %z = arith.constant 0 : index
  %d = arith.constant 4 : index
  %total = scf.for %i = %z to %n step %d iter_args(%s = %z) -> (index) {
    %left = arith.subi %n, %i : index
    %w = arith.minui %left, %d : index
    %next = arith.addi %s, %w : index
    scf.yield %next : index
  }
  return %total : index
}
func.func @signed(%x: i32) -> i1 {
  %c = arith.constant 1 : i32
  %t = arith.cmpi slt, %x, %c : i32
  return %t : i1
}
func.func @unsigned(%x: i32) -> i1 {
  %c = arith.constant 1 : i32
  %t = arith.cmpi ult, %x, %c : i32
  return %t : i1
}
