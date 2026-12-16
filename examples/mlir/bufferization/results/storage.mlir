module {
  func.func @one(%arg0: memref<4xi32, strided<[?], offset: ?>>, %arg1: i32) -> (memref<4xi32, strided<[?], offset: ?>>, memref<4xi32>) {
    %c0 = arith.constant 0 : index
    %alloc = memref.alloc() {alignment = 64 : i64} : memref<4xi32>
    memref.copy %arg0, %alloc : memref<4xi32, strided<[?], offset: ?>> to memref<4xi32>
    memref.store %arg1, %alloc[%c0] : memref<4xi32>
    %cast = memref.cast %alloc : memref<4xi32> to memref<4xi32, strided<[?], offset: ?>>
    return %arg0, %alloc : memref<4xi32, strided<[?], offset: ?>>, memref<4xi32>
  }
  func.func @all(%arg0: memref<4xi32, strided<[?], offset: ?>>, %arg1: i32) -> (memref<4xi32, strided<[?], offset: ?>>, memref<4xi32>) {
    %alloc = memref.alloc() {alignment = 64 : i64} : memref<4xi32>
    linalg.fill ins(%arg1 : i32) outs(%alloc : memref<4xi32>)
    %cast = memref.cast %alloc : memref<4xi32> to memref<4xi32, strided<[?], offset: ?>>
    return %arg0, %alloc : memref<4xi32, strided<[?], offset: ?>>, memref<4xi32>
  }
}

