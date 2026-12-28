#map = affine_map<()[s0] -> (s0 ceildiv 2)>
#map1 = affine_map<()[s0] -> (s0 ceildiv 3)>
#map2 = affine_map<(d0) -> (d0 * 2)>
#map3 = affine_map<(d0) -> (d0 * 3)>
#map4 = affine_map<(d0)[s0] -> (d0 * -2 + s0, 2)>
#map5 = affine_map<(d0)[s0] -> (d0 * -3 + s0, 3)>
#map6 = affine_map<(d0, d1) -> (d1)>
#map7 = affine_map<(d0, d1) -> (d0, d1)>
module {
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
    %c0_6 = arith.constant 0 : index
    %dim_7 = memref.dim %arg2, %c0_6 : memref<?x?xi32, strided<[?, ?], offset: ?>>
    %c1_8 = arith.constant 1 : index
    %dim_9 = memref.dim %arg2, %c1_8 : memref<?x?xi32, strided<[?, ?], offset: ?>>
    %alloc = memref.alloc(%dim_7, %dim_9) {alignment = 64 : i64} : memref<?x?xi32>
    memref.copy %arg2, %alloc : memref<?x?xi32, strided<[?, ?], offset: ?>> to memref<?x?xi32>
    linalg.matmul ins(%arg0, %arg1 : memref<?x?xi32, strided<[?, ?], offset: ?>>, memref<?x?xi32, strided<[?, ?], offset: ?>>) outs(%alloc : memref<?x?xi32>)
    %4 = affine.apply #map()[%dim_0]
    %5 = affine.apply #map1()[%dim_5]
    %c0_10 = arith.constant 0 : index
    %dim_11 = memref.dim %alloc, %c0_10 : memref<?x?xi32>
    %c1_12 = arith.constant 1 : index
    %dim_13 = memref.dim %alloc, %c1_12 : memref<?x?xi32>
    %alloc_14 = memref.alloc(%dim_11, %dim_13) {alignment = 64 : i64} : memref<?x?xi32>
    memref.copy %alloc, %alloc_14 : memref<?x?xi32> to memref<?x?xi32>
    scf.forall (%arg4, %arg5) in (%4, %5) {
      %6 = affine.apply #map2(%arg4)
      %7 = affine.apply #map3(%arg5)
      %8 = affine.min #map4(%arg4)[%dim_0]
      %9 = affine.min #map5(%arg5)[%dim_5]
      %subview = memref.subview %arg3[%7] [%9] [1] : memref<?xi32, strided<[?], offset: ?>> to memref<?xi32, strided<[?], offset: ?>>
      %subview_16 = memref.subview %alloc_14[%6, %7] [%8, %9] [1, 1] : memref<?x?xi32> to memref<?x?xi32, strided<[?, 1], offset: ?>>
      linalg.generic {indexing_maps = [#map6, #map7], iterator_types = ["parallel", "parallel"]} ins(%subview : memref<?xi32, strided<[?], offset: ?>>) outs(%subview_16 : memref<?x?xi32, strided<[?, 1], offset: ?>>) {
      ^bb0(%in: i32, %out: i32):
        %10 = arith.addi %out, %in : i32
        linalg.yield %10 : i32
      }
      %subview_17 = memref.subview %alloc_14[%6, %7] [%8, %9] [1, 1] : memref<?x?xi32> to memref<?x?xi32, strided<[?, 1], offset: ?>>
      memref.copy %subview_16, %subview_17 : memref<?x?xi32, strided<[?, 1], offset: ?>> to memref<?x?xi32, strided<[?, 1], offset: ?>>
    }
    %cast = memref.cast %alloc : memref<?x?xi32> to memref<?x?xi32, strided<[?, ?], offset: ?>>
    %cast_15 = memref.cast %alloc_14 : memref<?x?xi32> to memref<?x?xi32, strided<[?, ?], offset: ?>>
    return %alloc, %alloc_14 : memref<?x?xi32>, memref<?x?xi32>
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
    %c0_6 = arith.constant 0 : index
    %dim_7 = memref.dim %arg2, %c0_6 : memref<?x?xi32, strided<[?, ?], offset: ?>>
    %c1_8 = arith.constant 1 : index
    %dim_9 = memref.dim %arg2, %c1_8 : memref<?x?xi32, strided<[?, ?], offset: ?>>
    %alloc = memref.alloc(%dim_7, %dim_9) {alignment = 64 : i64} : memref<?x?xi32>
    memref.copy %arg2, %alloc : memref<?x?xi32, strided<[?, ?], offset: ?>> to memref<?x?xi32>
    linalg.matmul ins(%arg0, %arg1 : memref<?x?xi32, strided<[?, ?], offset: ?>>, memref<?x?xi32, strided<[?, ?], offset: ?>>) outs(%alloc : memref<?x?xi32>)
    %4 = affine.apply #map()[%dim_0]
    %5 = affine.apply #map1()[%dim_5]
    scf.forall (%arg4, %arg5) in (%4, %5) {
      %6 = affine.apply #map2(%arg4)
      %7 = affine.apply #map3(%arg5)
      %8 = affine.min #map4(%arg4)[%dim_0]
      %9 = affine.min #map5(%arg5)[%dim_5]
      %subview = memref.subview %arg3[%7] [%9] [1] : memref<?xi32, strided<[?], offset: ?>> to memref<?xi32, strided<[?], offset: ?>>
      %subview_10 = memref.subview %alloc[%6, %7] [%8, %9] [1, 1] : memref<?x?xi32> to memref<?x?xi32, strided<[?, 1], offset: ?>>
      linalg.generic {indexing_maps = [#map6, #map7], iterator_types = ["parallel", "parallel"]} ins(%subview : memref<?xi32, strided<[?], offset: ?>>) outs(%subview_10 : memref<?x?xi32, strided<[?, 1], offset: ?>>) {
      ^bb0(%in: i32, %out: i32):
        %10 = arith.addi %out, %in : i32
        linalg.yield %10 : i32
      }
      %subview_11 = memref.subview %alloc[%6, %7] [%8, %9] [1, 1] : memref<?x?xi32> to memref<?x?xi32, strided<[?, 1], offset: ?>>
      memref.copy %subview_10, %subview_11 : memref<?x?xi32, strided<[?, 1], offset: ?>> to memref<?x?xi32, strided<[?, 1], offset: ?>>
    }
    %cast = memref.cast %alloc : memref<?x?xi32> to memref<?x?xi32, strided<[?, ?], offset: ?>>
    return %alloc : memref<?x?xi32>
  }
}
