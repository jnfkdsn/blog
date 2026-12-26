module {
  func.func @latest(%arg0: memref<4xi32, strided<[?], offset: ?>>, %arg1: i32) -> (memref<4xi32, strided<[?], offset: ?>>, i32) {
    %c0 = arith.constant 0 : index
    memref.store %arg1, %arg0[%c0] : memref<4xi32, strided<[?], offset: ?>>
    %0 = memref.load %arg0[%c0] : memref<4xi32, strided<[?], offset: ?>>
    return %arg0, %0 : memref<4xi32, strided<[?], offset: ?>>, i32
  }
  func.func @both(%arg0: memref<4xi32, strided<[?], offset: ?>>, %arg1: i32) -> (memref<4xi32>, i32) {
    %c0 = arith.constant 0 : index
    %alloc = memref.alloc() {alignment = 64 : i64} : memref<4xi32>
    memref.copy %arg0, %alloc : memref<4xi32, strided<[?], offset: ?>> to memref<4xi32>
    memref.store %arg1, %alloc[%c0] : memref<4xi32>
    %0 = memref.load %arg0[%c0] : memref<4xi32, strided<[?], offset: ?>>
    %cast = memref.cast %alloc : memref<4xi32> to memref<4xi32, strided<[?], offset: ?>>
    return %alloc, %0 : memref<4xi32>, i32
  }
}
