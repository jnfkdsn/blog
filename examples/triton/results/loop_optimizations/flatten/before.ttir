module {
  tt.func public @nested(%out: !tt.ptr<i32>, %ni: i32, %nj: i32) {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %c10 = arith.constant 10 : i32
    %c100 = arith.constant 100 : i32
    %c1000 = arith.constant 1000 : i32
    %r = scf.for %i = %c0 to %ni step %c1 iter_args(%total = %c0) -> i32 : i32 {
      %start = arith.addi %total, %c100 : i32
      %base = arith.muli %i, %c10 : i32
      %inner = scf.for %j = %c0 to %nj step %c1 iter_args(%s = %start) -> i32 : i32 {
        %value = arith.addi %base, %j : i32
        %next = arith.addi %s, %value : i32
        scf.yield %next : i32
      }
      %finish = arith.addi %inner, %c1000 : i32
      scf.yield %finish : i32
    } {tt.flatten}
    tt.store %out, %r : !tt.ptr<i32>
    tt.return
  }
}
