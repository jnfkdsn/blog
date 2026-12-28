#map = affine_map<(d0) -> (-d0 + 3, 2)>
#map1 = affine_map<(d0) -> (-d0 + 5, 3)>
#map2 = affine_map<(d0, d1) -> (d0, d1)>
module {
  func.func @product(%arg0: memref<3x4xi32, strided<[?, ?], offset: ?>>, %arg1: memref<4x5xi32, strided<[?, ?], offset: ?>>) -> memref<3x5xi32> attributes {llvm.emit_c_interface} {
    %c2_i32 = arith.constant 2 : i32
    %c2 = arith.constant 2 : index
    %c5 = arith.constant 5 : index
    %c3 = arith.constant 3 : index
    %c0 = arith.constant 0 : index
    %c5_i32 = arith.constant 5 : i32
    %alloc = memref.alloc() {alignment = 64 : i64} : memref<3x5xi32>
    %alloc_0 = memref.alloc() {alignment = 64 : i64} : memref<3x5xi32>
    linalg.fill ins(%c5_i32 : i32) outs(%alloc_0 : memref<3x5xi32>)
    %0 = scf.for %arg2 = %c0 to %c3 step %c2 iter_args(%arg3 = %alloc) -> (memref<3x5xi32>) {
      %1 = scf.for %arg4 = %c0 to %c5 step %c3 iter_args(%arg5 = %arg3) -> (memref<3x5xi32>) {
        %2 = affine.min #map(%arg2)
        %3 = affine.min #map1(%arg4)
        %subview = memref.subview %arg0[%arg2, 0] [%2, 4] [1, 1] : memref<3x4xi32, strided<[?, ?], offset: ?>> to memref<?x4xi32, strided<[?, ?], offset: ?>>
        %subview_1 = memref.subview %arg1[0, %arg4] [4, %3] [1, 1] : memref<4x5xi32, strided<[?, ?], offset: ?>> to memref<4x?xi32, strided<[?, ?], offset: ?>>
        %subview_2 = memref.subview %alloc_0[%arg2, %arg4] [%2, %3] [1, 1] : memref<3x5xi32> to memref<?x?xi32, strided<[5, 1], offset: ?>>
        %c0_3 = arith.constant 0 : index
        %dim = memref.dim %subview_2, %c0_3 : memref<?x?xi32, strided<[5, 1], offset: ?>>
        %c1 = arith.constant 1 : index
        %dim_4 = memref.dim %subview_2, %c1 : memref<?x?xi32, strided<[5, 1], offset: ?>>
        %alloc_5 = memref.alloc(%dim, %dim_4) {alignment = 64 : i64} : memref<?x?xi32>
        memref.copy %subview_2, %alloc_5 : memref<?x?xi32, strided<[5, 1], offset: ?>> to memref<?x?xi32>
        linalg.matmul ins(%subview, %subview_1 : memref<?x4xi32, strided<[?, ?], offset: ?>>, memref<4x?xi32, strided<[?, ?], offset: ?>>) outs(%alloc_5 : memref<?x?xi32>)
        %subview_6 = memref.subview %arg5[%arg2, %arg4] [%2, %3] [1, 1] : memref<3x5xi32> to memref<?x?xi32, strided<[5, 1], offset: ?>>
        linalg.generic {indexing_maps = [#map2, #map2], iterator_types = ["parallel", "parallel"]} ins(%alloc_5 : memref<?x?xi32>) outs(%subview_6 : memref<?x?xi32, strided<[5, 1], offset: ?>>) {
        ^bb0(%in: i32, %out: i32):
          %4 = arith.muli %in, %c2_i32 : i32
          linalg.yield %4 : i32
        }
        %subview_7 = memref.subview %arg5[%arg2, %arg4] [%2, %3] [1, 1] : memref<3x5xi32> to memref<?x?xi32, strided<[5, 1], offset: ?>>
        memref.copy %subview_6, %subview_7 : memref<?x?xi32, strided<[5, 1], offset: ?>> to memref<?x?xi32, strided<[5, 1], offset: ?>>
        scf.yield %arg5 : memref<3x5xi32>
      }
      scf.yield %1 : memref<3x5xi32>
    }
    %cast = memref.cast %0 : memref<3x5xi32> to memref<3x5xi32, strided<[?, ?], offset: ?>>
    return %0 : memref<3x5xi32>
  }
}
