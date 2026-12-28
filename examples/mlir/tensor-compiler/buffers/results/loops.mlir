module {
  memref.global "private" constant @__constant_3xi32 : memref<3xi32> = dense<[10, -2, 4]> {alignment = 64 : i64}
  memref.global "private" constant @__constant_2x3xi32_0 : memref<2x3xi32> = dense<[[5, 6, 7], [8, 9, 10]]> {alignment = 64 : i64}
  memref.global "private" constant @__constant_2x3xi32 : memref<2x3xi32> = dense<[[2, 0, -1], [1, 3, 2]]> {alignment = 64 : i64}
  memref.global "private" constant @__constant_2x2xi32 : memref<2x2xi32> = dense<[[1, 2], [3, 4]]> {alignment = 64 : i64}
  func.func @both(%arg0: memref<?x?xi32, strided<[?, ?], offset: ?>>, %arg1: memref<?x?xi32, strided<[?, ?], offset: ?>>, %arg2: memref<?x?xi32, strided<[?, ?], offset: ?>>, %arg3: memref<?xi32, strided<[?], offset: ?>>) -> (memref<?x?xi32>, memref<?x?xi32>) {
    %c1 = arith.constant 1 : index
    %c0 = arith.constant 0 : index
    %dim = memref.dim %arg0, %c0 : memref<?x?xi32, strided<[?, ?], offset: ?>>
    %dim_0 = memref.dim %arg2, %c0 : memref<?x?xi32, strided<[?, ?], offset: ?>>
    %0 = arith.cmpi eq, %dim, %dim_0 : index
    cf.assert %0, "M mismatch"
    %dim_1 = memref.dim %arg0, %c1 : memref<?x?xi32, strided<[?, ?], offset: ?>>
    %dim_2 = memref.dim %arg1, %c0 : memref<?x?xi32, strided<[?, ?], offset: ?>>
    %1 = arith.cmpi eq, %dim_1, %dim_2 : index
    cf.assert %1, "K mismatch"
    %dim_3 = memref.dim %arg1, %c1 : memref<?x?xi32, strided<[?, ?], offset: ?>>
    %dim_4 = memref.dim %arg2, %c1 : memref<?x?xi32, strided<[?, ?], offset: ?>>
    %2 = arith.cmpi eq, %dim_3, %dim_4 : index
    cf.assert %2, "N mismatch"
    %dim_5 = memref.dim %arg3, %c0 : memref<?xi32, strided<[?], offset: ?>>
    %3 = arith.cmpi eq, %dim_3, %dim_5 : index
    cf.assert %3, "N mismatch"
    %alloc = memref.alloc(%dim_0, %dim_4) {alignment = 64 : i64} : memref<?x?xi32>
    memref.copy %arg2, %alloc : memref<?x?xi32, strided<[?, ?], offset: ?>> to memref<?x?xi32>
    scf.for %arg4 = %c0 to %dim step %c1 {
      scf.for %arg5 = %c0 to %dim_3 step %c1 {
        scf.for %arg6 = %c0 to %dim_1 step %c1 {
          %4 = memref.load %arg0[%arg4, %arg6] : memref<?x?xi32, strided<[?, ?], offset: ?>>
          %5 = memref.load %arg1[%arg6, %arg5] : memref<?x?xi32, strided<[?, ?], offset: ?>>
          %6 = memref.load %alloc[%arg4, %arg5] : memref<?x?xi32>
          %7 = arith.muli %4, %5 : i32
          %8 = arith.addi %6, %7 : i32
          memref.store %8, %alloc[%arg4, %arg5] : memref<?x?xi32>
        }
      }
    }
    %alloc_6 = memref.alloc(%dim_0, %dim_4) {alignment = 64 : i64} : memref<?x?xi32>
    memref.copy %alloc, %alloc_6 : memref<?x?xi32> to memref<?x?xi32>
    scf.for %arg4 = %c0 to %dim_0 step %c1 {
      scf.for %arg5 = %c0 to %dim_5 step %c1 {
        %4 = memref.load %arg3[%arg5] : memref<?xi32, strided<[?], offset: ?>>
        %5 = memref.load %alloc_6[%arg4, %arg5] : memref<?x?xi32>
        %6 = arith.addi %5, %4 : i32
        memref.store %6, %alloc_6[%arg4, %arg5] : memref<?x?xi32>
      }
    }
    return %alloc, %alloc_6 : memref<?x?xi32>, memref<?x?xi32>
  }
  func.func @last(%arg0: memref<?x?xi32, strided<[?, ?], offset: ?>>, %arg1: memref<?x?xi32, strided<[?, ?], offset: ?>>, %arg2: memref<?x?xi32, strided<[?, ?], offset: ?>>, %arg3: memref<?xi32, strided<[?], offset: ?>>) -> memref<?x?xi32> {
    %c1 = arith.constant 1 : index
    %c0 = arith.constant 0 : index
    %dim = memref.dim %arg0, %c0 : memref<?x?xi32, strided<[?, ?], offset: ?>>
    %dim_0 = memref.dim %arg2, %c0 : memref<?x?xi32, strided<[?, ?], offset: ?>>
    %0 = arith.cmpi eq, %dim, %dim_0 : index
    cf.assert %0, "M mismatch"
    %dim_1 = memref.dim %arg0, %c1 : memref<?x?xi32, strided<[?, ?], offset: ?>>
    %dim_2 = memref.dim %arg1, %c0 : memref<?x?xi32, strided<[?, ?], offset: ?>>
    %1 = arith.cmpi eq, %dim_1, %dim_2 : index
    cf.assert %1, "K mismatch"
    %dim_3 = memref.dim %arg1, %c1 : memref<?x?xi32, strided<[?, ?], offset: ?>>
    %dim_4 = memref.dim %arg2, %c1 : memref<?x?xi32, strided<[?, ?], offset: ?>>
    %2 = arith.cmpi eq, %dim_3, %dim_4 : index
    cf.assert %2, "N mismatch"
    %dim_5 = memref.dim %arg3, %c0 : memref<?xi32, strided<[?], offset: ?>>
    %3 = arith.cmpi eq, %dim_3, %dim_5 : index
    cf.assert %3, "N mismatch"
    %alloc = memref.alloc(%dim_0, %dim_4) {alignment = 64 : i64} : memref<?x?xi32>
    memref.copy %arg2, %alloc : memref<?x?xi32, strided<[?, ?], offset: ?>> to memref<?x?xi32>
    scf.for %arg4 = %c0 to %dim step %c1 {
      scf.for %arg5 = %c0 to %dim_3 step %c1 {
        scf.for %arg6 = %c0 to %dim_1 step %c1 {
          %4 = memref.load %arg0[%arg4, %arg6] : memref<?x?xi32, strided<[?, ?], offset: ?>>
          %5 = memref.load %arg1[%arg6, %arg5] : memref<?x?xi32, strided<[?, ?], offset: ?>>
          %6 = memref.load %alloc[%arg4, %arg5] : memref<?x?xi32>
          %7 = arith.muli %4, %5 : i32
          %8 = arith.addi %6, %7 : i32
          memref.store %8, %alloc[%arg4, %arg5] : memref<?x?xi32>
        }
      }
    }
    scf.for %arg4 = %c0 to %dim_0 step %c1 {
      scf.for %arg5 = %c0 to %dim_5 step %c1 {
        %4 = memref.load %arg3[%arg5] : memref<?xi32, strided<[?], offset: ?>>
        %5 = memref.load %alloc[%arg4, %arg5] : memref<?x?xi32>
        %6 = arith.addi %5, %4 : i32
        memref.store %6, %alloc[%arg4, %arg5] : memref<?x?xi32>
      }
    }
    return %alloc : memref<?x?xi32>
  }
  func.func @probe() -> i32 {
    %true = arith.constant true
    %c1 = arith.constant 1 : index
    %c0 = arith.constant 0 : index
    %0 = memref.get_global @__constant_2x2xi32 : memref<2x2xi32>
    %1 = memref.get_global @__constant_2x3xi32 : memref<2x3xi32>
    %2 = memref.get_global @__constant_2x3xi32_0 : memref<2x3xi32>
    %3 = memref.get_global @__constant_3xi32 : memref<3xi32>
    %cast = memref.cast %0 : memref<2x2xi32> to memref<?x?xi32, strided<[?, ?], offset: ?>>
    %cast_0 = memref.cast %1 : memref<2x3xi32> to memref<?x?xi32, strided<[?, ?], offset: ?>>
    %cast_1 = memref.cast %2 : memref<2x3xi32> to memref<?x?xi32, strided<[?, ?], offset: ?>>
    %cast_2 = memref.cast %3 : memref<3xi32> to memref<?xi32, strided<[?], offset: ?>>
    %4:2 = call @both(%cast, %cast_0, %cast_1, %cast_2) : (memref<?x?xi32, strided<[?, ?], offset: ?>>, memref<?x?xi32, strided<[?, ?], offset: ?>>, memref<?x?xi32, strided<[?, ?], offset: ?>>, memref<?xi32, strided<[?], offset: ?>>) -> (memref<?x?xi32>, memref<?x?xi32>)
    %5 = memref.load %4#0[%c1, %c0] : memref<?x?xi32>
    %6 = memref.load %4#1[%c1, %c0] : memref<?x?xi32>
    %7 = arith.addi %5, %6 : i32
    %base_buffer, %offset, %sizes:2, %strides:2 = memref.extract_strided_metadata %4#0 : memref<?x?xi32> -> memref<i32>, index, index, index, index, index
    %base_buffer_3, %offset_4, %sizes_5:2, %strides_6:2 = memref.extract_strided_metadata %4#1 : memref<?x?xi32> -> memref<i32>, index, index, index, index, index
    %alloc = memref.alloc() : memref<2xindex>
    %alloc_7 = memref.alloc() : memref<2xi1>
    %alloc_8 = memref.alloc() : memref<0xindex>
    %intptr = memref.extract_aligned_pointer_as_index %4#0 : memref<?x?xi32> -> index
    memref.store %intptr, %alloc[%c0] : memref<2xindex>
    %intptr_9 = memref.extract_aligned_pointer_as_index %4#1 : memref<?x?xi32> -> index
    memref.store %intptr_9, %alloc[%c1] : memref<2xindex>
    memref.store %true, %alloc_7[%c0] : memref<2xi1>
    memref.store %true, %alloc_7[%c1] : memref<2xi1>
    %cast_10 = memref.cast %alloc : memref<2xindex> to memref<?xindex>
    %cast_11 = memref.cast %alloc_7 : memref<2xi1> to memref<?xi1>
    %cast_12 = memref.cast %alloc_8 : memref<0xindex> to memref<?xindex>
    %alloc_13 = memref.alloc() : memref<2xi1>
    %alloc_14 = memref.alloc() : memref<0xi1>
    %cast_15 = memref.cast %alloc_13 : memref<2xi1> to memref<?xi1>
    %cast_16 = memref.cast %alloc_14 : memref<0xi1> to memref<?xi1>
    call @dealloc_helper(%cast_10, %cast_12, %cast_11, %cast_15, %cast_16) : (memref<?xindex>, memref<?xindex>, memref<?xi1>, memref<?xi1>, memref<?xi1>) -> ()
    %8 = memref.load %alloc_13[%c0] : memref<2xi1>
    scf.if %8 {
      memref.dealloc %base_buffer : memref<i32>
    }
    %9 = memref.load %alloc_13[%c1] : memref<2xi1>
    scf.if %9 {
      memref.dealloc %base_buffer_3 : memref<i32>
    }
    memref.dealloc %alloc : memref<2xindex>
    memref.dealloc %alloc_8 : memref<0xindex>
    memref.dealloc %alloc_7 : memref<2xi1>
    memref.dealloc %alloc_13 : memref<2xi1>
    memref.dealloc %alloc_14 : memref<0xi1>
    return %7 : i32
  }
  func.func private @dealloc_helper(%arg0: memref<?xindex>, %arg1: memref<?xindex>, %arg2: memref<?xi1>, %arg3: memref<?xi1>, %arg4: memref<?xi1>) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %true = arith.constant true
    %false = arith.constant false
    %dim = memref.dim %arg0, %c0 : memref<?xindex>
    %dim_0 = memref.dim %arg1, %c0 : memref<?xindex>
    scf.for %arg5 = %c0 to %dim_0 step %c1 {
      memref.store %false, %arg4[%arg5] : memref<?xi1>
    }
    scf.for %arg5 = %c0 to %dim step %c1 {
      %0 = memref.load %arg0[%arg5] : memref<?xindex>
      %1 = memref.load %arg2[%arg5] : memref<?xi1>
      %2 = scf.for %arg6 = %c0 to %dim_0 step %c1 iter_args(%arg7 = %true) -> (i1) {
        %5 = memref.load %arg1[%arg6] : memref<?xindex>
        %6 = arith.cmpi eq, %5, %0 : index
        scf.if %6 {
          %9 = memref.load %arg4[%arg6] : memref<?xi1>
          %10 = arith.ori %9, %1 : i1
          memref.store %10, %arg4[%arg6] : memref<?xi1>
        }
        %7 = arith.cmpi ne, %5, %0 : index
        %8 = arith.andi %arg7, %7 : i1
        scf.yield %8 : i1
      }
      %3 = scf.for %arg6 = %c0 to %arg5 step %c1 iter_args(%arg7 = %2) -> (i1) {
        %5 = memref.load %arg0[%arg6] : memref<?xindex>
        %6 = arith.cmpi ne, %5, %0 : index
        %7 = arith.andi %arg7, %6 : i1
        scf.yield %7 : i1
      }
      %4 = arith.andi %3, %1 : i1
      memref.store %4, %arg3[%arg5] : memref<?xi1>
    }
    return
  }
}
