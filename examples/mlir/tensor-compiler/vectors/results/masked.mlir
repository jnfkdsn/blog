#map = affine_map<(d0)[s0] -> (-d0 + s0, 4)>
module {
  func.func @elementwise(%arg0: memref<?xf32>, %arg1: memref<?xf32>) attributes {llvm.emit_c_interface} {
    %cst = arith.constant dense<2.000000e+00> : vector<4xf32>
    %cst_0 = arith.constant dense<1.000000e+00> : vector<4xf32>
    %cst_1 = arith.constant 0.000000e+00 : f32
    %c4 = arith.constant 4 : index
    %c0 = arith.constant 0 : index
    %dim = memref.dim %arg0, %c0 : memref<?xf32>
    scf.for %arg2 = %c0 to %dim step %c4 {
      %0 = affine.min #map(%arg2)[%dim]
      %subview = memref.subview %arg0[%arg2] [%0] [1] : memref<?xf32> to memref<?xf32, strided<[1], offset: ?>>
      %subview_2 = memref.subview %arg1[%arg2] [%0] [1] : memref<?xf32> to memref<?xf32, strided<[1], offset: ?>>
      %1 = vector.create_mask %0 : vector<4xi1>
      %2 = vector.mask %1 { vector.transfer_read %subview[%c0], %cst_1 {in_bounds = [true]} : memref<?xf32, strided<[1], offset: ?>>, vector<4xf32> } : vector<4xi1> -> vector<4xf32>
      %3 = arith.addf %2, %cst_0 : vector<4xf32>
      %4 = arith.mulf %3, %cst : vector<4xf32>
      vector.mask %1 { vector.transfer_write %4, %subview_2[%c0] {in_bounds = [true]} : vector<4xf32>, memref<?xf32, strided<[1], offset: ?>> } : vector<4xi1>
    }
    return
  }
}
