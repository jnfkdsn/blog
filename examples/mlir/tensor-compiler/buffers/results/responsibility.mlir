module {
  func.func @identity(%arg0: memref<4xi32>) -> memref<4xi32> {
    %false = arith.constant false
    %0 = scf.if %false -> (memref<4xi32>) {
      scf.yield %arg0 : memref<4xi32>
    } else {
      %2 = bufferization.clone %arg0 : memref<4xi32> to memref<4xi32>
      scf.yield %2 : memref<4xi32>
    }
    %true = arith.constant true
    %base_buffer, %offset, %sizes, %strides = memref.extract_strided_metadata %arg0 : memref<4xi32> -> memref<i32>, index, index, index
    %base_buffer_0, %offset_1, %sizes_2, %strides_3 = memref.extract_strided_metadata %0 : memref<4xi32> -> memref<i32>, index, index, index
    %1 = bufferization.dealloc (%base_buffer, %base_buffer_0 : memref<i32>, memref<i32>) if (%false, %true) retain (%0 : memref<4xi32>)
    return %0 : memref<4xi32>
  }
  func.func @choose(%arg0: memref<4xi32>, %arg1: i1, %arg2: i32) -> i32 {
    %false = arith.constant false
    %false_0 = arith.constant false
    %c0 = arith.constant 0 : index
    %0:2 = scf.if %arg1 -> (memref<4xi32>, i1) {
      %true = arith.constant true
      %alloc = memref.alloc() : memref<4xi32>
      memref.store %arg2, %alloc[%c0] : memref<4xi32>
      %base_buffer_5, %offset_6, %sizes_7, %strides_8 = memref.extract_strided_metadata %alloc : memref<4xi32> -> memref<i32>, index, index, index
      %2 = bufferization.dealloc (%base_buffer_5 : memref<i32>) if (%true) retain (%alloc : memref<4xi32>)
      scf.yield %alloc, %2 : memref<4xi32>, i1
    } else {
      %false_5 = arith.constant false
      %2 = bufferization.dealloc retain (%arg0 : memref<4xi32>)
      scf.yield %arg0, %2 : memref<4xi32>, i1
    }
    %1 = memref.load %0#0[%c0] : memref<4xi32>
    %base_buffer, %offset, %sizes, %strides = memref.extract_strided_metadata %arg0 : memref<4xi32> -> memref<i32>, index, index, index
    %base_buffer_1, %offset_2, %sizes_3, %strides_4 = memref.extract_strided_metadata %0#0 : memref<4xi32> -> memref<i32>, index, index, index
    bufferization.dealloc (%base_buffer, %base_buffer_1 : memref<i32>, memref<i32>) if (%false_0, %0#1)
    return %1 : i32
  }
  func.func @carry(%arg0: memref<4xi32>, %arg1: index) -> i32 {
    %false = arith.constant false
    %false_0 = arith.constant false
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c1_i32 = arith.constant 1 : i32
    %0:2 = scf.for %arg2 = %c0 to %arg1 step %c1 iter_args(%arg3 = %arg0, %arg4 = %false) -> (memref<4xi32>, i1) {
      %true = arith.constant true
      %alloc = memref.alloc() : memref<4xi32>
      %2 = memref.load %arg3[%c0] : memref<4xi32>
      %3 = arith.addi %2, %c1_i32 : i32
      memref.store %3, %alloc[%c0] : memref<4xi32>
      %base_buffer_5, %offset_6, %sizes_7, %strides_8 = memref.extract_strided_metadata %arg3 : memref<4xi32> -> memref<i32>, index, index, index
      %base_buffer_9, %offset_10, %sizes_11, %strides_12 = memref.extract_strided_metadata %alloc : memref<4xi32> -> memref<i32>, index, index, index
      %4 = bufferization.dealloc (%base_buffer_5, %base_buffer_9 : memref<i32>, memref<i32>) if (%arg4, %true) retain (%alloc : memref<4xi32>)
      scf.yield %alloc, %4 : memref<4xi32>, i1
    }
    %1 = memref.load %0#0[%c0] : memref<4xi32>
    %base_buffer, %offset, %sizes, %strides = memref.extract_strided_metadata %arg0 : memref<4xi32> -> memref<i32>, index, index, index
    %base_buffer_1, %offset_2, %sizes_3, %strides_4 = memref.extract_strided_metadata %0#0 : memref<4xi32> -> memref<i32>, index, index, index
    bufferization.dealloc (%base_buffer, %base_buffer_1 : memref<i32>, memref<i32>) if (%false_0, %0#1)
    return %1 : i32
  }
}
