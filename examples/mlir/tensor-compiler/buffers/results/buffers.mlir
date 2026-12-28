#map = affine_map<(d0, d1) -> (d1)>
#map1 = affine_map<(d0, d1) -> (d0, d1)>
module {
  memref.global "private" constant @__constant_3xi32 : memref<3xi32> = dense<[10, -2, 4]> {alignment = 64 : i64}
  memref.global "private" constant @__constant_2x3xi32_0 : memref<2x3xi32> = dense<[[5, 6, 7], [8, 9, 10]]> {alignment = 64 : i64}
  memref.global "private" constant @__constant_2x3xi32 : memref<2x3xi32> = dense<[[2, 0, -1], [1, 3, 2]]> {alignment = 64 : i64}
  memref.global "private" constant @__constant_2x2xi32 : memref<2x2xi32> = dense<[[1, 2], [3, 4]]> {alignment = 64 : i64}
  func.func @both(%arg0: memref<?x?xi32, strided<[?, ?], offset: ?>>, %arg1: memref<?x?xi32, strided<[?, ?], offset: ?>>, %arg2: memref<?x?xi32, strided<[?, ?], offset: ?>>, %arg3: memref<?xi32, strided<[?], offset: ?>>) -> (memref<?x?xi32>, memref<?x?xi32>) {
    %c0 = arith.constant 0 : index
    %dim = memref.dim %arg0, %c0 : memref<?x?xi32, strided<[?, ?], offset: ?>>
    %c0_0 = arith.constant 0 : index
    %dim_1 = memref.dim %arg2, %c0_0 : memref<?x?xi32, strided<[?, ?], offset: ?>>
    %0 = arith.cmpi eq, %dim, %dim_1 : index
    cf.assert %0, "M mismatch"
    %c1 = arith.constant 1 : index
    %dim_2 = memref.dim %arg0, %c1 : memref<?x?xi32, strided<[?, ?], offset: ?>>
    %c0_3 = arith.constant 0 : index
    %dim_4 = memref.dim %arg1, %c0_3 : memref<?x?xi32, strided<[?, ?], offset: ?>>
    %1 = arith.cmpi eq, %dim_2, %dim_4 : index
    cf.assert %1, "K mismatch"
    %c1_5 = arith.constant 1 : index
    %dim_6 = memref.dim %arg1, %c1_5 : memref<?x?xi32, strided<[?, ?], offset: ?>>
    %c1_7 = arith.constant 1 : index
    %dim_8 = memref.dim %arg2, %c1_7 : memref<?x?xi32, strided<[?, ?], offset: ?>>
    %2 = arith.cmpi eq, %dim_6, %dim_8 : index
    cf.assert %2, "N mismatch"
    %c1_9 = arith.constant 1 : index
    %dim_10 = memref.dim %arg1, %c1_9 : memref<?x?xi32, strided<[?, ?], offset: ?>>
    %c0_11 = arith.constant 0 : index
    %dim_12 = memref.dim %arg3, %c0_11 : memref<?xi32, strided<[?], offset: ?>>
    %3 = arith.cmpi eq, %dim_10, %dim_12 : index
    cf.assert %3, "N mismatch"
    %c0_13 = arith.constant 0 : index
    %dim_14 = memref.dim %arg2, %c0_13 : memref<?x?xi32, strided<[?, ?], offset: ?>>
    %c1_15 = arith.constant 1 : index
    %dim_16 = memref.dim %arg2, %c1_15 : memref<?x?xi32, strided<[?, ?], offset: ?>>
    %alloc = memref.alloc(%dim_14, %dim_16) {alignment = 64 : i64} : memref<?x?xi32>
    memref.copy %arg2, %alloc : memref<?x?xi32, strided<[?, ?], offset: ?>> to memref<?x?xi32>
    linalg.matmul ins(%arg0, %arg1 : memref<?x?xi32, strided<[?, ?], offset: ?>>, memref<?x?xi32, strided<[?, ?], offset: ?>>) outs(%alloc : memref<?x?xi32>)
    %c0_17 = arith.constant 0 : index
    %dim_18 = memref.dim %alloc, %c0_17 : memref<?x?xi32>
    %c1_19 = arith.constant 1 : index
    %dim_20 = memref.dim %alloc, %c1_19 : memref<?x?xi32>
    %alloc_21 = memref.alloc(%dim_18, %dim_20) {alignment = 64 : i64} : memref<?x?xi32>
    memref.copy %alloc, %alloc_21 : memref<?x?xi32> to memref<?x?xi32>
    linalg.generic {indexing_maps = [#map, #map1], iterator_types = ["parallel", "parallel"]} ins(%arg3 : memref<?xi32, strided<[?], offset: ?>>) outs(%alloc_21 : memref<?x?xi32>) {
    ^bb0(%in: i32, %out: i32):
      %4 = arith.addi %out, %in : i32
      linalg.yield %4 : i32
    }
    %cast = memref.cast %alloc : memref<?x?xi32> to memref<?x?xi32, strided<[?, ?], offset: ?>>
    %cast_22 = memref.cast %alloc_21 : memref<?x?xi32> to memref<?x?xi32, strided<[?, ?], offset: ?>>
    return %alloc, %alloc_21 : memref<?x?xi32>, memref<?x?xi32>
  }
  func.func @last(%arg0: memref<?x?xi32, strided<[?, ?], offset: ?>>, %arg1: memref<?x?xi32, strided<[?, ?], offset: ?>>, %arg2: memref<?x?xi32, strided<[?, ?], offset: ?>>, %arg3: memref<?xi32, strided<[?], offset: ?>>) -> memref<?x?xi32> {
    %c0 = arith.constant 0 : index
    %dim = memref.dim %arg0, %c0 : memref<?x?xi32, strided<[?, ?], offset: ?>>
    %c0_0 = arith.constant 0 : index
    %dim_1 = memref.dim %arg2, %c0_0 : memref<?x?xi32, strided<[?, ?], offset: ?>>
    %0 = arith.cmpi eq, %dim, %dim_1 : index
    cf.assert %0, "M mismatch"
    %c1 = arith.constant 1 : index
    %dim_2 = memref.dim %arg0, %c1 : memref<?x?xi32, strided<[?, ?], offset: ?>>
    %c0_3 = arith.constant 0 : index
    %dim_4 = memref.dim %arg1, %c0_3 : memref<?x?xi32, strided<[?, ?], offset: ?>>
    %1 = arith.cmpi eq, %dim_2, %dim_4 : index
    cf.assert %1, "K mismatch"
    %c1_5 = arith.constant 1 : index
    %dim_6 = memref.dim %arg1, %c1_5 : memref<?x?xi32, strided<[?, ?], offset: ?>>
    %c1_7 = arith.constant 1 : index
    %dim_8 = memref.dim %arg2, %c1_7 : memref<?x?xi32, strided<[?, ?], offset: ?>>
    %2 = arith.cmpi eq, %dim_6, %dim_8 : index
    cf.assert %2, "N mismatch"
    %c1_9 = arith.constant 1 : index
    %dim_10 = memref.dim %arg1, %c1_9 : memref<?x?xi32, strided<[?, ?], offset: ?>>
    %c0_11 = arith.constant 0 : index
    %dim_12 = memref.dim %arg3, %c0_11 : memref<?xi32, strided<[?], offset: ?>>
    %3 = arith.cmpi eq, %dim_10, %dim_12 : index
    cf.assert %3, "N mismatch"
    %c0_13 = arith.constant 0 : index
    %dim_14 = memref.dim %arg2, %c0_13 : memref<?x?xi32, strided<[?, ?], offset: ?>>
    %c1_15 = arith.constant 1 : index
    %dim_16 = memref.dim %arg2, %c1_15 : memref<?x?xi32, strided<[?, ?], offset: ?>>
    %alloc = memref.alloc(%dim_14, %dim_16) {alignment = 64 : i64} : memref<?x?xi32>
    memref.copy %arg2, %alloc : memref<?x?xi32, strided<[?, ?], offset: ?>> to memref<?x?xi32>
    linalg.matmul ins(%arg0, %arg1 : memref<?x?xi32, strided<[?, ?], offset: ?>>, memref<?x?xi32, strided<[?, ?], offset: ?>>) outs(%alloc : memref<?x?xi32>)
    linalg.generic {indexing_maps = [#map, #map1], iterator_types = ["parallel", "parallel"]} ins(%arg3 : memref<?xi32, strided<[?], offset: ?>>) outs(%alloc : memref<?x?xi32>) {
    ^bb0(%in: i32, %out: i32):
      %4 = arith.addi %out, %in : i32
      linalg.yield %4 : i32
    }
    %cast = memref.cast %alloc : memref<?x?xi32> to memref<?x?xi32, strided<[?, ?], offset: ?>>
    return %alloc : memref<?x?xi32>
  }
  func.func @probe() -> i32 {
    %0 = memref.get_global @__constant_2x2xi32 : memref<2x2xi32>
    %1 = memref.get_global @__constant_2x3xi32 : memref<2x3xi32>
    %2 = memref.get_global @__constant_2x3xi32_0 : memref<2x3xi32>
    %3 = memref.get_global @__constant_3xi32 : memref<3xi32>
    %cast = memref.cast %0 : memref<2x2xi32> to memref<?x?xi32>
    %cast_0 = memref.cast %1 : memref<2x3xi32> to memref<?x?xi32>
    %cast_1 = memref.cast %2 : memref<2x3xi32> to memref<?x?xi32>
    %cast_2 = memref.cast %3 : memref<3xi32> to memref<?xi32>
    %cast_3 = memref.cast %cast : memref<?x?xi32> to memref<?x?xi32, strided<[?, ?], offset: ?>>
    %cast_4 = memref.cast %cast_0 : memref<?x?xi32> to memref<?x?xi32, strided<[?, ?], offset: ?>>
    %cast_5 = memref.cast %cast_1 : memref<?x?xi32> to memref<?x?xi32, strided<[?, ?], offset: ?>>
    %cast_6 = memref.cast %cast_2 : memref<?xi32> to memref<?xi32, strided<[?], offset: ?>>
    %4:2 = call @both(%cast_3, %cast_4, %cast_5, %cast_6) : (memref<?x?xi32, strided<[?, ?], offset: ?>>, memref<?x?xi32, strided<[?, ?], offset: ?>>, memref<?x?xi32, strided<[?, ?], offset: ?>>, memref<?xi32, strided<[?], offset: ?>>) -> (memref<?x?xi32>, memref<?x?xi32>)
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %5 = memref.load %4#0[%c1, %c0] : memref<?x?xi32>
    %6 = memref.load %4#1[%c1, %c0] : memref<?x?xi32>
    %7 = arith.addi %5, %6 : i32
    return %7 : i32
  }
}
