module {
  func.func @update(%arg0: memref<4xi32, strided<[?], offset: ?>>, %arg1: i32) -> memref<4xi32, strided<[?], offset: ?>> {
    %c0 = arith.constant 0 : index
    memref.store %arg1, %arg0[%c0] : memref<4xi32, strided<[?], offset: ?>>
    return %arg0 : memref<4xi32, strided<[?], offset: ?>>
  }
  func.func @observe(%arg0: memref<4xi32, strided<[?], offset: ?>>, %arg1: i32) -> (memref<4xi32>, i32) {
    %c0 = arith.constant 0 : index
    %alloc = memref.alloc() {alignment = 64 : i64} : memref<4xi32>
    memref.copy %arg0, %alloc : memref<4xi32, strided<[?], offset: ?>> to memref<4xi32>
    memref.store %arg1, %alloc[%c0] : memref<4xi32>
    %0 = memref.load %arg0[%c0] : memref<4xi32, strided<[?], offset: ?>>
    %cast = memref.cast %alloc : memref<4xi32> to memref<4xi32, strided<[?], offset: ?>>
    return %alloc, %0 : memref<4xi32>, i32
  }
  func.func @early(%arg0: memref<4xi32, strided<[?], offset: ?>>, %arg1: i32) -> (memref<4xi32, strided<[?], offset: ?>>, i32) {
    %c0 = arith.constant 0 : index
    %0 = memref.load %arg0[%c0] : memref<4xi32, strided<[?], offset: ?>>
    memref.store %arg1, %arg0[%c0] : memref<4xi32, strided<[?], offset: ?>>
    return %arg0, %0 : memref<4xi32, strided<[?], offset: ?>>, i32
  }
  func.func @fill(%arg0: memref<4xi32, strided<[?], offset: ?>>, %arg1: i32) -> (memref<4xi32>, i32) {
    %c0 = arith.constant 0 : index
    %alloc = memref.alloc() {alignment = 64 : i64} : memref<4xi32>
    linalg.fill ins(%arg1 : i32) outs(%alloc : memref<4xi32>)
    %0 = memref.load %arg0[%c0] : memref<4xi32, strided<[?], offset: ?>>
    %cast = memref.cast %alloc : memref<4xi32> to memref<4xi32, strided<[?], offset: ?>>
    return %alloc, %0 : memref<4xi32>, i32
  }
}
