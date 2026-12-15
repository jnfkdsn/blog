module {
  func.func @sum_and_count(%n: index)
      -> (index, index) {
    %zero = arith.constant 0 : index
    %one = arith.constant 1 : index
    %r:2 = scf.for %i = %zero to %n
        step %one
        iter_args(%sum = %zero,
                  %count = %zero)
        -> (index, index) {
      %sum_next = arith.addi %sum, %i
          : index
      %count_next = arith.addi %count, %one
          : index
      scf.yield %sum_next, %count_next
          : index, index
    }
    return %r#0, %r#1 : index, index
  }
}
