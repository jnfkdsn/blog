#map = affine_map<(d0, d1) -> (d1)>
#map1 = affine_map<(d0, d1) -> (d0, d1)>
module {
  func.func @both(%arg0: memref<?x?xi32, strided<[?, ?], offset: ?>>, %arg1: memref<?x?xi32, strided<[?, ?], offset: ?>>, %arg2: memref<?x?xi32, strided<[?, ?], offset: ?>>, %arg3: memref<?xi32, strided<[?], offset: ?>>) -> (memref<?x?xi32, strided<[?, ?], offset: ?>>, memref<?x?xi32>) {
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
    linalg.matmul ins(%arg0, %arg1 : memref<?x?xi32, strided<[?, ?], offset: ?>>, memref<?x?xi32, strided<[?, ?], offset: ?>>) outs(%arg2 : memref<?x?xi32, strided<[?, ?], offset: ?>>)
    %alloc = memref.alloc(%dim_0, %dim_4) {alignment = 64 : i64} : memref<?x?xi32>
    memref.copy %arg2, %alloc : memref<?x?xi32, strided<[?, ?], offset: ?>> to memref<?x?xi32>
    linalg.generic {indexing_maps = [#map, #map1], iterator_types = ["parallel", "parallel"]} ins(%arg3 : memref<?xi32, strided<[?], offset: ?>>) outs(%alloc : memref<?x?xi32>) {
    ^bb0(%in: i32, %out: i32):
      %4 = arith.addi %out, %in : i32
      linalg.yield %4 : i32
    }
    %c0_6 = arith.constant 0 : index
    %dim_7 = memref.dim %arg2, %c0_6 : memref<?x?xi32, strided<[?, ?], offset: ?>>
    %c1_8 = arith.constant 1 : index
    %dim_9 = memref.dim %arg2, %c1_8 : memref<?x?xi32, strided<[?, ?], offset: ?>>
    %alloc_10 = memref.alloc(%dim_7, %dim_9) : memref<?x?xi32>
    %cast = memref.cast %alloc_10 : memref<?x?xi32> to memref<?x?xi32, strided<[?, ?], offset: ?>>
    memref.copy %arg2, %cast : memref<?x?xi32, strided<[?, ?], offset: ?>> to memref<?x?xi32, strided<[?, ?], offset: ?>>
    return %cast, %alloc : memref<?x?xi32, strided<[?, ?], offset: ?>>, memref<?x?xi32>
  }
  func.func @last(%arg0: memref<?x?xi32, strided<[?, ?], offset: ?>>, %arg1: memref<?x?xi32, strided<[?, ?], offset: ?>>, %arg2: memref<?x?xi32, strided<[?, ?], offset: ?>>, %arg3: memref<?xi32, strided<[?], offset: ?>>) -> memref<?x?xi32, strided<[?, ?], offset: ?>> {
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
    linalg.matmul ins(%arg0, %arg1 : memref<?x?xi32, strided<[?, ?], offset: ?>>, memref<?x?xi32, strided<[?, ?], offset: ?>>) outs(%arg2 : memref<?x?xi32, strided<[?, ?], offset: ?>>)
    linalg.generic {indexing_maps = [#map, #map1], iterator_types = ["parallel", "parallel"]} ins(%arg3 : memref<?xi32, strided<[?], offset: ?>>) outs(%arg2 : memref<?x?xi32, strided<[?, ?], offset: ?>>) {
    ^bb0(%in: i32, %out: i32):
      %4 = arith.addi %out, %in : i32
      linalg.yield %4 : i32
    }
    %c0_6 = arith.constant 0 : index
    %dim_7 = memref.dim %arg2, %c0_6 : memref<?x?xi32, strided<[?, ?], offset: ?>>
    %c1_8 = arith.constant 1 : index
    %dim_9 = memref.dim %arg2, %c1_8 : memref<?x?xi32, strided<[?, ?], offset: ?>>
    %alloc = memref.alloc(%dim_7, %dim_9) : memref<?x?xi32>
    %cast = memref.cast %alloc : memref<?x?xi32> to memref<?x?xi32, strided<[?, ?], offset: ?>>
    memref.copy %arg2, %cast : memref<?x?xi32, strided<[?, ?], offset: ?>> to memref<?x?xi32, strided<[?, ?], offset: ?>>
    return %cast : memref<?x?xi32, strided<[?, ?], offset: ?>>
  }
}
