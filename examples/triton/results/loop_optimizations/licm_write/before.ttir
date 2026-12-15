module {
  tt.func public @repeat_read(%x: !tt.ptr<i32>, %out: !tt.ptr<i32>, %n: i32, %enabled: i1) {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %c2 = arith.constant 2 : i32
    %result = scf.for %i = %c0 to %n step %c1 iter_args(%sum = %c0) -> i32 : i32 {
      %v = tt.load %x, %enabled, %c0 : !tt.ptr<i32>
      %twice = arith.muli %v, %c2 : i32
      %next = arith.addi %sum, %twice : i32
      %new = arith.addi %v, %c1 : i32
      tt.store %x, %new, %enabled : !tt.ptr<i32>
      scf.yield %next : i32
    }
    tt.store %out, %result : !tt.ptr<i32>
    tt.return
  }
}
