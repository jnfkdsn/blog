func.func @views(%x: memref<32xi32>, %p: index) -> (i32, i32) attributes {llvm.emit_c_interface} {
  %u = memref.subview %x[2] [12] [2]
    : memref<32xi32> to memref<12xi32, strided<[2], offset: 2>>
  %v = memref.subview %u[1] [4] [3]
    : memref<12xi32, strided<[2], offset: 2>> to memref<4xi32, strided<[6], offset: 4>>
  %r = memref.reinterpret_cast %u to offset: [1], sizes: [4], strides: [3]
    : memref<12xi32, strided<[2], offset: 2>> to memref<4xi32, strided<[3], offset: 1>>
  %a = memref.load %v[%p] : memref<4xi32, strided<[6], offset: 4>>
  %b = memref.load %r[%p] : memref<4xi32, strided<[3], offset: 1>>
  return %a, %b : i32, i32
}

func.func @at(%x: memref<?x?xi32, strided<[?,?], offset: ?>>, %i: index, %j: index)
    -> i32 attributes {llvm.emit_c_interface} {
  %v = memref.load %x[%i,%j] : memref<?x?xi32, strided<[?,?], offset: ?>>
  return %v : i32
}
