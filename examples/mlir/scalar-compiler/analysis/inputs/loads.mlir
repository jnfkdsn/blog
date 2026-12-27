func.func private @touch(memref<2xi32>)

func.func @same(%p: memref<2xi32>, %v: i32) -> i32 {
  %i = arith.constant 0 : index
  %a = memref.load %p[%i] : memref<2xi32>
  memref.store %v, %p[%i] : memref<2xi32>
  %b = memref.load %p[%i] : memref<2xi32>
  %s = arith.addi %a, %b : i32
  return %s : i32
}

func.func @other_index(%p: memref<2xi32>, %v: i32) -> i32 {
  %i = arith.constant 0 : index
  %j = arith.constant 1 : index
  %a = memref.load %p[%i] : memref<2xi32>
  memref.store %v, %p[%j] : memref<2xi32>
  %b = memref.load %p[%i] : memref<2xi32>
  %s = arith.addi %a, %b : i32
  return %s : i32
}

func.func @args(%p: memref<2xi32>, %q: memref<2xi32>, %v: i32) -> i32 {
  %i = arith.constant 0 : index
  %a = memref.load %p[%i] : memref<2xi32>
  memref.store %v, %q[%i] : memref<2xi32>
  %b = memref.load %p[%i] : memref<2xi32>
  %s = arith.addi %a, %b : i32
  return %s : i32
}

func.func @fresh(%x: i32, %v: i32) -> i32 {
  %i = arith.constant 0 : index
  %p = memref.alloca() : memref<2xi32>
  %q = memref.alloca() : memref<2xi32>
  memref.store %x, %p[%i] : memref<2xi32>
  %a = memref.load %p[%i] : memref<2xi32>
  memref.store %v, %q[%i] : memref<2xi32>
  %b = memref.load %p[%i] : memref<2xi32>
  %s = arith.addi %a, %b : i32
  return %s : i32
}

func.func @quiet(%p: memref<2xi32>) -> i32 {
  %i = arith.constant 0 : index
  %a = memref.load %p[%i] : memref<2xi32>
  %two = arith.addi %a, %a : i32
  %b = memref.load %p[%i] : memref<2xi32>
  %s = arith.addi %two, %b : i32
  return %s : i32
}

func.func @nested(%p: memref<2xi32>, %v: i32, %c: i1) -> i32 {
  %i = arith.constant 0 : index
  %a = memref.load %p[%i] : memref<2xi32>
  scf.if %c {
    memref.store %v, %p[%i] : memref<2xi32>
  }
  %b = memref.load %p[%i] : memref<2xi32>
  %s = arith.addi %a, %b : i32
  return %s : i32
}

func.func @call(%p: memref<2xi32>) -> i32 {
  %i = arith.constant 0 : index
  %a = memref.load %p[%i] : memref<2xi32>
  func.call @touch(%p) : (memref<2xi32>) -> ()
  %b = memref.load %p[%i] : memref<2xi32>
  %s = arith.addi %a, %b : i32
  return %s : i32
}
