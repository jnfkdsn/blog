// Each sibling has an available division only if it is already in the entry.
func.func @siblings(%flag: i32, %x: i32, %d: i32) -> i32 {
  %c = arith.trunci %flag : i32 to i1
  cf.cond_br %c, ^left, ^right
^left:
  %a = arith.divsi %x, %d : i32
  return %a : i32
^right:
  %b = arith.divsi %x, %d : i32
  return %b : i32
}

func.func @dominating(%flag: i32, %x: i32, %d: i32) -> i32 {
  %a = arith.divsi %x, %d : i32
  %c = arith.trunci %flag : i32 to i1
  cf.cond_br %c, ^left, ^right
^left:
  return %a : i32
^right:
  %b = arith.divsi %x, %d : i32
  return %b : i32
}

func.func @discard(%p: memref<2xi32>, %c: i1, %v: i32) {
  %i = arith.constant 0 : index
  scf.if %c {
    %unused = memref.load %p[%i] : memref<2xi32>
  }
  scf.if %c {
    memref.store %v, %p[%i] : memref<2xi32>
  }
  return
}
