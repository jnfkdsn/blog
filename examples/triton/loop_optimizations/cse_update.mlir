module {
  tt.func public @recurrence(%out: !tt.ptr<i32>, %n: i32, %step: i32) {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %step2 = arith.addi %step, %c1 : i32
    %pair:2 = scf.for %i = %c0 to %n step %c1 iter_args(%p = %c0, %q = %c0) -> (i32, i32) : i32 {
      %pn = arith.addi %p, %step : i32
      %qn = arith.addi %q, %step2 : i32
      scf.yield %pn, %qn : i32, i32
    }
    %out1 = tt.addptr %out, %c1 : !tt.ptr<i32>, i32
    tt.store %out, %pair#0 : !tt.ptr<i32>
    tt.store %out1, %pair#1 : !tt.ptr<i32>
    tt.return
  }
}
