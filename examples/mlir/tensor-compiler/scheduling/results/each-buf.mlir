#map = affine_map<(d0)[s0] -> (-d0 + s0, 2)>
#map1 = affine_map<(d0)[s0] -> (-d0 + s0, 3)>
#map2 = affine_map<(d0, d1) -> (d1)>
#map3 = affine_map<(d0, d1) -> (d0, d1)>
module {
  func.func @both(%arg0: memref<?x?xi32, strided<[?, ?], offset: ?>>, %arg1: memref<?x?xi32, strided<[?, ?], offset: ?>>, %arg2: memref<?x?xi32, strided<[?, ?], offset: ?>>, %arg3: memref<?xi32, strided<[?], offset: ?>>) -> (memref<?x?xi32>, memref<?x?xi32>) {
    %c3 = arith.constant 3 : index
    %c2 = arith.constant 2 : index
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
    %alloc_10 = memref.alloc(%dim_0, %dim_4) {alignment = 64 : i64} : memref<?x?xi32>
    %4 = scf.for %arg4 = %c0 to %dim_0 step %c2 iter_args(%arg5 = %alloc_10) -> (memref<?x?xi32>) {
      %5 = scf.for %arg6 = %c0 to %dim_5 step %c3 iter_args(%arg7 = %arg5) -> (memref<?x?xi32>) {
        %6 = affine.min #map(%arg4)[%dim_0]
        %7 = affine.min #map1(%arg6)[%dim_5]
        %subview = memref.subview %arg3[%arg6] [%7] [1] : memref<?xi32, strided<[?], offset: ?>> to memref<?xi32, strided<[?], offset: ?>>
        %subview_12 = memref.subview %arg0[%arg4, 0] [%6, %dim_1] [1, 1] : memref<?x?xi32, strided<[?, ?], offset: ?>> to memref<?x?xi32, strided<[?, ?], offset: ?>>
        %subview_13 = memref.subview %arg1[0, %arg6] [%dim_1, %7] [1, 1] : memref<?x?xi32, strided<[?, ?], offset: ?>> to memref<?x?xi32, strided<[?, ?], offset: ?>>
        %subview_14 = memref.subview %arg2[%arg4, %arg6] [%6, %7] [1, 1] : memref<?x?xi32, strided<[?, ?], offset: ?>> to memref<?x?xi32, strided<[?, ?], offset: ?>>
        %c0_15 = arith.constant 0 : index
        %dim_16 = memref.dim %subview_14, %c0_15 : memref<?x?xi32, strided<[?, ?], offset: ?>>
        %c1_17 = arith.constant 1 : index
        %dim_18 = memref.dim %subview_14, %c1_17 : memref<?x?xi32, strided<[?, ?], offset: ?>>
        %alloc_19 = memref.alloc(%dim_16, %dim_18) {alignment = 64 : i64} : memref<?x?xi32>
        memref.copy %subview_14, %alloc_19 : memref<?x?xi32, strided<[?, ?], offset: ?>> to memref<?x?xi32>
        linalg.matmul ins(%subview_12, %subview_13 : memref<?x?xi32, strided<[?, ?], offset: ?>>, memref<?x?xi32, strided<[?, ?], offset: ?>>) outs(%alloc_19 : memref<?x?xi32>)
        %subview_20 = memref.subview %arg7[%arg4, %arg6] [%6, %7] [1, 1] : memref<?x?xi32> to memref<?x?xi32, strided<[?, 1], offset: ?>>
        linalg.generic {indexing_maps = [#map2, #map3, #map3], iterator_types = ["parallel", "parallel"]} ins(%subview, %alloc_19 : memref<?xi32, strided<[?], offset: ?>>, memref<?x?xi32>) outs(%subview_20 : memref<?x?xi32, strided<[?, 1], offset: ?>>) {
        ^bb0(%in: i32, %in_22: i32, %out: i32):
          %8 = arith.addi %in_22, %in : i32
          linalg.yield %8 : i32
        }
        %subview_21 = memref.subview %arg7[%arg4, %arg6] [%6, %7] [1, 1] : memref<?x?xi32> to memref<?x?xi32, strided<[?, 1], offset: ?>>
        memref.copy %subview_20, %subview_21 : memref<?x?xi32, strided<[?, 1], offset: ?>> to memref<?x?xi32, strided<[?, 1], offset: ?>>
        scf.yield %arg7 : memref<?x?xi32>
      }
      scf.yield %5 : memref<?x?xi32>
    }
    %cast = memref.cast %alloc : memref<?x?xi32> to memref<?x?xi32, strided<[?, ?], offset: ?>>
    %cast_11 = memref.cast %4 : memref<?x?xi32> to memref<?x?xi32, strided<[?, ?], offset: ?>>
    return %alloc, %4 : memref<?x?xi32>, memref<?x?xi32>
  }
  func.func @last(%arg0: memref<?x?xi32, strided<[?, ?], offset: ?>>, %arg1: memref<?x?xi32, strided<[?, ?], offset: ?>>, %arg2: memref<?x?xi32, strided<[?, ?], offset: ?>>, %arg3: memref<?xi32, strided<[?], offset: ?>>) -> memref<?x?xi32> {
    %c3 = arith.constant 3 : index
    %c2 = arith.constant 2 : index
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
    %4 = scf.for %arg4 = %c0 to %dim_0 step %c2 iter_args(%arg5 = %alloc) -> (memref<?x?xi32>) {
      %5 = scf.for %arg6 = %c0 to %dim_5 step %c3 iter_args(%arg7 = %arg5) -> (memref<?x?xi32>) {
        %6 = affine.min #map(%arg4)[%dim_0]
        %7 = affine.min #map1(%arg6)[%dim_5]
        %subview = memref.subview %arg3[%arg6] [%7] [1] : memref<?xi32, strided<[?], offset: ?>> to memref<?xi32, strided<[?], offset: ?>>
        %subview_6 = memref.subview %arg0[%arg4, 0] [%6, %dim_1] [1, 1] : memref<?x?xi32, strided<[?, ?], offset: ?>> to memref<?x?xi32, strided<[?, ?], offset: ?>>
        %subview_7 = memref.subview %arg1[0, %arg6] [%dim_1, %7] [1, 1] : memref<?x?xi32, strided<[?, ?], offset: ?>> to memref<?x?xi32, strided<[?, ?], offset: ?>>
        %subview_8 = memref.subview %arg2[%arg4, %arg6] [%6, %7] [1, 1] : memref<?x?xi32, strided<[?, ?], offset: ?>> to memref<?x?xi32, strided<[?, ?], offset: ?>>
        %c0_9 = arith.constant 0 : index
        %dim_10 = memref.dim %subview_8, %c0_9 : memref<?x?xi32, strided<[?, ?], offset: ?>>
        %c1_11 = arith.constant 1 : index
        %dim_12 = memref.dim %subview_8, %c1_11 : memref<?x?xi32, strided<[?, ?], offset: ?>>
        %alloc_13 = memref.alloc(%dim_10, %dim_12) {alignment = 64 : i64} : memref<?x?xi32>
        memref.copy %subview_8, %alloc_13 : memref<?x?xi32, strided<[?, ?], offset: ?>> to memref<?x?xi32>
        linalg.matmul ins(%subview_6, %subview_7 : memref<?x?xi32, strided<[?, ?], offset: ?>>, memref<?x?xi32, strided<[?, ?], offset: ?>>) outs(%alloc_13 : memref<?x?xi32>)
        %subview_14 = memref.subview %arg7[%arg4, %arg6] [%6, %7] [1, 1] : memref<?x?xi32> to memref<?x?xi32, strided<[?, 1], offset: ?>>
        linalg.generic {indexing_maps = [#map2, #map3, #map3], iterator_types = ["parallel", "parallel"]} ins(%subview, %alloc_13 : memref<?xi32, strided<[?], offset: ?>>, memref<?x?xi32>) outs(%subview_14 : memref<?x?xi32, strided<[?, 1], offset: ?>>) {
        ^bb0(%in: i32, %in_16: i32, %out: i32):
          %8 = arith.addi %in_16, %in : i32
          linalg.yield %8 : i32
        }
        %subview_15 = memref.subview %arg7[%arg4, %arg6] [%6, %7] [1, 1] : memref<?x?xi32> to memref<?x?xi32, strided<[?, 1], offset: ?>>
        memref.copy %subview_14, %subview_15 : memref<?x?xi32, strided<[?, 1], offset: ?>> to memref<?x?xi32, strided<[?, 1], offset: ?>>
        scf.yield %arg7 : memref<?x?xi32>
      }
      scf.yield %5 : memref<?x?xi32>
    }
    %cast = memref.cast %4 : memref<?x?xi32> to memref<?x?xi32, strided<[?, ?], offset: ?>>
    return %4 : memref<?x?xi32>
  }
}
