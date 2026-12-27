func.func private @outside(i32) -> i32

func.func @loop(%n: index, %x: i32, %d: i32) -> i32 {
  %zero = arith.constant 0 : index
  %one = arith.constant 1 : index
  %two = arith.constant 2 : i32
  %seed = arith.constant 0 : i32
  %r = scf.for %i = %zero to %n step %one iter_args(%v = %seed) -> (i32) {
    %a = arith.addi %x, %two : i32
    %q = arith.divsi %a, %two : i32
    %u = arith.divsi %x, %d : i32
    %seen = func.call @outside(%q) : (i32) -> i32
    %sum = arith.addi %u, %q : i32
    %s = arith.addi %v, %sum : i32
    scf.yield %s : i32
  }
  return %r : i32
}

func.func @unused(%x: i32, %d: i32) -> i32 {
  %ignored = arith.divsi %x, %d : i32
  %seen = func.call @outside(%x) : (i32) -> i32
  return %x : i32
}
