module {
  tt.func public @sum_indices(%out: !tt.ptr<i32>, %n: i32) {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %c5 = arith.constant 5 : i32
    %r = scf.for %i = %c0 to %n step %c1 iter_args(%s = %c5) -> i32 : i32 {
      %next = arith.addi %s, %i : i32
      scf.yield %next : i32
    } {tt.loop_unroll_factor = 2 : i32}
    tt.store %out, %r : !tt.ptr<i32>
    tt.return
  }
}
