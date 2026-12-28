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
    cf.br ^bb1(%c0 : index)
  ^bb1(%4: index):  // 2 preds: ^bb0, ^bb8
    %5 = arith.cmpi slt, %4, %dim : index
    cf.cond_br %5, ^bb2, ^bb9
  ^bb2:  // pred: ^bb1
    cf.br ^bb3(%c0 : index)
  ^bb3(%6: index):  // 2 preds: ^bb2, ^bb7
    %7 = arith.cmpi slt, %6, %dim_3 : index
    cf.cond_br %7, ^bb4, ^bb8
  ^bb4:  // pred: ^bb3
    cf.br ^bb5(%c0 : index)
  ^bb5(%8: index):  // 2 preds: ^bb4, ^bb6
    %9 = arith.cmpi slt, %8, %dim_1 : index
    cf.cond_br %9, ^bb6, ^bb7
  ^bb6:  // pred: ^bb5
    %10 = memref.load %arg0[%4, %8] : memref<?x?xi32, strided<[?, ?], offset: ?>>
    %11 = memref.load %arg1[%8, %6] : memref<?x?xi32, strided<[?, ?], offset: ?>>
    %12 = memref.load %alloc[%4, %6] : memref<?x?xi32>
    %13 = arith.muli %10, %11 : i32
    %14 = arith.addi %12, %13 : i32
    memref.store %14, %alloc[%4, %6] : memref<?x?xi32>
    %15 = arith.addi %8, %c1 : index
    cf.br ^bb5(%15 : index)
  ^bb7:  // pred: ^bb5
    %16 = arith.addi %6, %c1 : index
    cf.br ^bb3(%16 : index)
  ^bb8:  // pred: ^bb3
    %17 = arith.addi %4, %c1 : index
    cf.br ^bb1(%17 : index)
  ^bb9:  // pred: ^bb1
    %alloc_6 = memref.alloc(%dim_0, %dim_4) {alignment = 64 : i64} : memref<?x?xi32>
    memref.copy %alloc, %alloc_6 : memref<?x?xi32> to memref<?x?xi32>
    cf.br ^bb10(%c0 : index)
  ^bb10(%18: index):  // 2 preds: ^bb9, ^bb14
    %19 = arith.cmpi slt, %18, %dim_0 : index
    cf.cond_br %19, ^bb11, ^bb15
  ^bb11:  // pred: ^bb10
    cf.br ^bb12(%c0 : index)
  ^bb12(%20: index):  // 2 preds: ^bb11, ^bb13
    %21 = arith.cmpi slt, %20, %dim_5 : index
    cf.cond_br %21, ^bb13, ^bb14
  ^bb13:  // pred: ^bb12
    %22 = memref.load %arg3[%20] : memref<?xi32, strided<[?], offset: ?>>
    %23 = memref.load %alloc_6[%18, %20] : memref<?x?xi32>
    %24 = arith.addi %23, %22 : i32
    memref.store %24, %alloc_6[%18, %20] : memref<?x?xi32>
    %25 = arith.addi %20, %c1 : index
    cf.br ^bb12(%25 : index)
  ^bb14:  // pred: ^bb12
    %26 = arith.addi %18, %c1 : index
    cf.br ^bb10(%26 : index)
  ^bb15:  // pred: ^bb10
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
    cf.br ^bb1(%c0 : index)
  ^bb1(%4: index):  // 2 preds: ^bb0, ^bb8
    %5 = arith.cmpi slt, %4, %dim : index
    cf.cond_br %5, ^bb2, ^bb9
  ^bb2:  // pred: ^bb1
    cf.br ^bb3(%c0 : index)
  ^bb3(%6: index):  // 2 preds: ^bb2, ^bb7
    %7 = arith.cmpi slt, %6, %dim_3 : index
    cf.cond_br %7, ^bb4, ^bb8
  ^bb4:  // pred: ^bb3
    cf.br ^bb5(%c0 : index)
  ^bb5(%8: index):  // 2 preds: ^bb4, ^bb6
    %9 = arith.cmpi slt, %8, %dim_1 : index
    cf.cond_br %9, ^bb6, ^bb7
  ^bb6:  // pred: ^bb5
    %10 = memref.load %arg0[%4, %8] : memref<?x?xi32, strided<[?, ?], offset: ?>>
    %11 = memref.load %arg1[%8, %6] : memref<?x?xi32, strided<[?, ?], offset: ?>>
    %12 = memref.load %alloc[%4, %6] : memref<?x?xi32>
    %13 = arith.muli %10, %11 : i32
    %14 = arith.addi %12, %13 : i32
    memref.store %14, %alloc[%4, %6] : memref<?x?xi32>
    %15 = arith.addi %8, %c1 : index
    cf.br ^bb5(%15 : index)
  ^bb7:  // pred: ^bb5
    %16 = arith.addi %6, %c1 : index
    cf.br ^bb3(%16 : index)
  ^bb8:  // pred: ^bb3
    %17 = arith.addi %4, %c1 : index
    cf.br ^bb1(%17 : index)
  ^bb9:  // pred: ^bb1
    cf.br ^bb10(%c0 : index)
  ^bb10(%18: index):  // 2 preds: ^bb9, ^bb14
    %19 = arith.cmpi slt, %18, %dim_0 : index
    cf.cond_br %19, ^bb11, ^bb15
  ^bb11:  // pred: ^bb10
    cf.br ^bb12(%c0 : index)
  ^bb12(%20: index):  // 2 preds: ^bb11, ^bb13
    %21 = arith.cmpi slt, %20, %dim_5 : index
    cf.cond_br %21, ^bb13, ^bb14
  ^bb13:  // pred: ^bb12
    %22 = memref.load %arg3[%20] : memref<?xi32, strided<[?], offset: ?>>
    %23 = memref.load %alloc[%18, %20] : memref<?x?xi32>
    %24 = arith.addi %23, %22 : i32
    memref.store %24, %alloc[%18, %20] : memref<?x?xi32>
    %25 = arith.addi %20, %c1 : index
    cf.br ^bb12(%25 : index)
  ^bb14:  // pred: ^bb12
    %26 = arith.addi %18, %c1 : index
    cf.br ^bb10(%26 : index)
  ^bb15:  // pred: ^bb10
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
    cf.cond_br %8, ^bb1, ^bb2
  ^bb1:  // pred: ^bb0
    memref.dealloc %base_buffer : memref<i32>
    cf.br ^bb2
  ^bb2:  // 2 preds: ^bb0, ^bb1
    %9 = memref.load %alloc_13[%c1] : memref<2xi1>
    cf.cond_br %9, ^bb3, ^bb4
  ^bb3:  // pred: ^bb2
    memref.dealloc %base_buffer_3 : memref<i32>
    cf.br ^bb4
  ^bb4:  // 2 preds: ^bb2, ^bb3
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
    cf.br ^bb1(%c0 : index)
  ^bb1(%0: index):  // 2 preds: ^bb0, ^bb2
    %1 = arith.cmpi slt, %0, %dim_0 : index
    cf.cond_br %1, ^bb2, ^bb3
  ^bb2:  // pred: ^bb1
    memref.store %false, %arg4[%0] : memref<?xi1>
    %2 = arith.addi %0, %c1 : index
    cf.br ^bb1(%2 : index)
  ^bb3:  // pred: ^bb1
    cf.br ^bb4(%c0 : index)
  ^bb4(%3: index):  // 2 preds: ^bb3, ^bb13
    %4 = arith.cmpi slt, %3, %dim : index
    cf.cond_br %4, ^bb5, ^bb14
  ^bb5:  // pred: ^bb4
    %5 = memref.load %arg0[%3] : memref<?xindex>
    %6 = memref.load %arg2[%3] : memref<?xi1>
    cf.br ^bb6(%c0, %true : index, i1)
  ^bb6(%7: index, %8: i1):  // 2 preds: ^bb5, ^bb9
    %9 = arith.cmpi slt, %7, %dim_0 : index
    cf.cond_br %9, ^bb7, ^bb10
  ^bb7:  // pred: ^bb6
    %10 = memref.load %arg1[%7] : memref<?xindex>
    %11 = arith.cmpi eq, %10, %5 : index
    cf.cond_br %11, ^bb8, ^bb9
  ^bb8:  // pred: ^bb7
    %12 = memref.load %arg4[%7] : memref<?xi1>
    %13 = arith.ori %12, %6 : i1
    memref.store %13, %arg4[%7] : memref<?xi1>
    cf.br ^bb9
  ^bb9:  // 2 preds: ^bb7, ^bb8
    %14 = arith.cmpi ne, %10, %5 : index
    %15 = arith.andi %8, %14 : i1
    %16 = arith.addi %7, %c1 : index
    cf.br ^bb6(%16, %15 : index, i1)
  ^bb10:  // pred: ^bb6
    cf.br ^bb11(%c0, %8 : index, i1)
  ^bb11(%17: index, %18: i1):  // 2 preds: ^bb10, ^bb12
    %19 = arith.cmpi slt, %17, %3 : index
    cf.cond_br %19, ^bb12, ^bb13
  ^bb12:  // pred: ^bb11
    %20 = memref.load %arg0[%17] : memref<?xindex>
    %21 = arith.cmpi ne, %20, %5 : index
    %22 = arith.andi %18, %21 : i1
    %23 = arith.addi %17, %c1 : index
    cf.br ^bb11(%23, %22 : index, i1)
  ^bb13:  // pred: ^bb11
    %24 = arith.andi %18, %6 : i1
    memref.store %24, %arg3[%3] : memref<?xi1>
    %25 = arith.addi %3, %c1 : index
    cf.br ^bb4(%25 : index)
  ^bb14:  // pred: ^bb4
    return
  }
}
