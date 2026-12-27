func.func @sum(%n: index, %x: i32, %d: i32) -> i32 {
  %lo = arith.constant 0 : index
  %step = arith.constant 1 : index
  %zero = arith.constant 0 : i32
  %two = arith.constant 2 : i32
  %minus = arith.constant -1 : i32
  %r = scf.for %i = %lo to %n step %step iter_args(%s = %zero) -> i32 {
    %q = arith.divsi %x, %two : i32
    %t = arith.addi %q, %s : i32
    scf.yield %t : i32
  }
  return %r : i32
}
