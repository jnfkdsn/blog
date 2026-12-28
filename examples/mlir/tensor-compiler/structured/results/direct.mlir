module {
  func.func @restore(%arg0: memref<?x3x3xi32>) -> memref<?x3x3xi32> {
    %c0 = arith.constant 0 : index
    %dim = memref.dim %arg0, %c0 : memref<?x3x3xi32>
    %collapse_shape = memref.collapse_shape %arg0 [[0, 1], [2]] : memref<?x3x3xi32> into memref<?x3xi32>
    %c0_0 = arith.constant 0 : index
    %dim_1 = memref.dim %collapse_shape, %c0_0 : memref<?x3xi32>
    %c3 = arith.constant 3 : index
    %0 = arith.divsi %dim_1, %c3 : index
    %expand_shape = memref.expand_shape %collapse_shape [[0, 1], [2]] output_shape [%0, 3, 3] : memref<?x3xi32> into memref<?x3x3xi32>
    return %expand_shape : memref<?x3x3xi32>
  }
}
