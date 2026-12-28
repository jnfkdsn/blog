module {
  func.func @window(%arg0: memref<8xi32>, %arg1: memref<4xi32>) -> (memref<8xi32>, i32) {
    %c0 = arith.constant 0 : index
    %subview = memref.subview %arg0[4] [4] [1] : memref<8xi32> to memref<4xi32, strided<[1], offset: 4>>
    %alloc = memref.alloc() {alignment = 64 : i64} : memref<4xi32>
    memref.copy %subview, %alloc : memref<4xi32, strided<[1], offset: 4>> to memref<4xi32>
    %subview_0 = memref.subview %arg0[0] [4] [1] : memref<8xi32> to memref<4xi32, strided<[1]>>
    memref.copy %arg1, %subview_0 : memref<4xi32> to memref<4xi32, strided<[1]>>
    %0 = memref.load %alloc[%c0] : memref<4xi32>
    return %arg0, %0 : memref<8xi32>, i32
  }
}
