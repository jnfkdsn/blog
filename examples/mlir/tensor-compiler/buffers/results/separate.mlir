#map = affine_map<(d0, d1) -> (d1)>
#map1 = affine_map<(d0, d1) -> (d0, d1)>
module {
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
    %dim_17 = memref.dim %alloc, %c0 : memref<?x?xi32>
    %dim_18 = memref.dim %alloc, %c1 : memref<?x?xi32>
    %alloc_19 = memref.alloc(%dim_17, %dim_18) {alignment = 64 : i64} : memref<?x?xi32>
    linalg.generic {indexing_maps = [#map, #map1, #map1], iterator_types = ["parallel", "parallel"]} ins(%arg3, %alloc : memref<?xi32, strided<[?], offset: ?>>, memref<?x?xi32>) outs(%alloc_19 : memref<?x?xi32>) {
    ^bb0(%in: i32, %in_21: i32, %out: i32):
      %4 = arith.addi %in_21, %in : i32
      linalg.yield %4 : i32
    }
    %cast = memref.cast %alloc : memref<?x?xi32> to memref<?x?xi32, strided<[?, ?], offset: ?>>
    %cast_20 = memref.cast %alloc_19 : memref<?x?xi32> to memref<?x?xi32, strided<[?, ?], offset: ?>>
    return %alloc, %alloc_19 : memref<?x?xi32>, memref<?x?xi32>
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
}
