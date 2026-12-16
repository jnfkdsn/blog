module {
  func.func @positive(%a: memref<?xi32>)
      -> i32 attributes {llvm.emit_c_interface} {
    %lo = arith.constant 0 : index
    %step = arith.constant 1 : index
    %n = memref.dim %a, %lo : memref<?xi32>
    %zero = arith.constant 0 : i32
    %sum = scf.for %i = %lo to %n step %step
        iter_args(%s = %zero) -> (i32) {
      %v = memref.load %a[%i] : memref<?xi32>
      %take = arith.cmpi sgt, %v, %zero : i32
      %next = scf.if %take -> (i32) {
        %t = arith.addi %s, %v : i32
        scf.yield %t : i32
      } else {
        scf.yield %s : i32
      }
      scf.yield %next : i32
    }
    return %sum : i32
  }

  func.func @first_square(%limit: i64) -> i64 {
    %z = arith.constant 0 : i32
    %one = arith.constant 1 : i32
    %r:2 = scf.while (%i = %z)
        : (i32) -> (i32, i64) {
      %w = arith.extsi %i : i32 to i64
      %q = arith.muli %w, %w : i64
      %more = arith.cmpi slt, %q, %limit : i64
      scf.condition(%more) %i, %q : i32, i64
    } do {
    ^bb0(%j: i32, %square: i64):
      %k = arith.addi %j, %one : i32
      scf.yield %k : i32
    }
    return %r#1 : i64
  }
}
