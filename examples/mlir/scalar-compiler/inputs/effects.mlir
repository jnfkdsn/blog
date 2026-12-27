func.func private @outside(i32) -> i32
func.func @observe(%mem: memref<4xi32>, %i: index, %x: i32, %d: i32, %c: i1) -> i32 {
  %two = arith.constant 2 : i32
  %a = arith.divsi %x, %two : i32
  %b = arith.divsi %x, %d : i32
  %v = memref.load %mem[%i] : memref<4xi32>
  scf.if %c {
    memref.store %x, %mem[%i] : memref<4xi32>
  }
  %unused = func.call @outside(%x) : (i32) -> i32
  return %a : i32
}
