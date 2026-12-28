module {
  func.func @identity(%arg0: memref<4xi32>) -> memref<4xi32> {
    %alloc = memref.alloc() : memref<4xi32>
    memref.copy %arg0, %alloc : memref<4xi32> to memref<4xi32>
    return %alloc : memref<4xi32>
  }
  func.func @choose(%arg0: memref<4xi32>, %arg1: i1, %arg2: i32) -> i32 {
    %c0 = arith.constant 0 : index
    %0 = scf.if %arg1 -> (memref<4xi32>) {
      %alloc = memref.alloc() : memref<4xi32>
      memref.store %arg2, %alloc[%c0] : memref<4xi32>
      scf.yield %alloc : memref<4xi32>
    } else {
      scf.yield %arg0 : memref<4xi32>
    }
    %1 = memref.load %0[%c0] : memref<4xi32>
    %base_buffer, %offset, %sizes, %strides = memref.extract_strided_metadata %0 : memref<4xi32> -> memref<i32>, index, index, index
    scf.if %arg1 {
      memref.dealloc %base_buffer : memref<i32>
    }
    return %1 : i32
  }
  func.func @carry(%arg0: memref<4xi32>, %arg1: index) -> i32 {
    %true = arith.constant true
    %false = arith.constant false
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c1_i32 = arith.constant 1 : i32
    %0:2 = scf.for %arg2 = %c0 to %arg1 step %c1 iter_args(%arg3 = %arg0, %arg4 = %false) -> (memref<4xi32>, i1) {
      %alloc = memref.alloc() : memref<4xi32>
      %2 = memref.load %arg3[%c0] : memref<4xi32>
      %3 = arith.addi %2, %c1_i32 : i32
      memref.store %3, %alloc[%c0] : memref<4xi32>
      %base_buffer_0, %offset_1, %sizes_2, %strides_3 = memref.extract_strided_metadata %arg3 : memref<4xi32> -> memref<i32>, index, index, index
      scf.if %arg4 {
        memref.dealloc %base_buffer_0 : memref<i32>
      }
      scf.yield %alloc, %true : memref<4xi32>, i1
    }
    %1 = memref.load %0#0[%c0] : memref<4xi32>
    %base_buffer, %offset, %sizes, %strides = memref.extract_strided_metadata %0#0 : memref<4xi32> -> memref<i32>, index, index, index
    scf.if %0#1 {
      memref.dealloc %base_buffer : memref<i32>
    }
    return %1 : i32
  }
}
