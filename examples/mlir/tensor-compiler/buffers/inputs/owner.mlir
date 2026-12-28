func.func @identity(%x: memref<4xi32>) -> memref<4xi32> {
  return %x : memref<4xi32>
}

func.func @choose(%x: memref<4xi32>, %take: i1, %v: i32) -> i32 {
  %z = arith.constant 0 : index
  %a = scf.if %take -> (memref<4xi32>) {
    %t = memref.alloc() : memref<4xi32>
    memref.store %v, %t[%z] : memref<4xi32>
    scf.yield %t : memref<4xi32>
  } else {
    scf.yield %x : memref<4xi32>
  }
  %p = memref.load %a[%z] : memref<4xi32>
  return %p : i32
}

func.func @carry(%x: memref<4xi32>, %n: index) -> i32 {
  %z = arith.constant 0 : index
  %one = arith.constant 1 : index
  %c1 = arith.constant 1 : i32
  %a = scf.for %i = %z to %n step %one iter_args(%prev = %x) -> (memref<4xi32>) {
    %t = memref.alloc() : memref<4xi32>
    %p = memref.load %prev[%z] : memref<4xi32>
    %q = arith.addi %p, %c1 : i32
    memref.store %q, %t[%z] : memref<4xi32>
    scf.yield %t : memref<4xi32>
  }
  %p = memref.load %a[%z] : memref<4xi32>
  return %p : i32
}
