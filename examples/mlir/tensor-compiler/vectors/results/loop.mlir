module {
  func.func @elementwise(%arg0: memref<?xf32>, %arg1: memref<?xf32>) attributes {llvm.emit_c_interface} {
    %c1 = arith.constant 1 : index
    %cst = arith.constant 1.000000e+00 : f32
    %cst_0 = arith.constant 2.000000e+00 : f32
    %c0 = arith.constant 0 : index
    %dim = memref.dim %arg0, %c0 : memref<?xf32>
    scf.for %arg2 = %c0 to %dim step %c1 {
      %0 = memref.load %arg0[%arg2] : memref<?xf32>
      %1 = arith.addf %0, %cst : f32
      %2 = arith.mulf %1, %cst_0 : f32
      memref.store %2, %arg1[%arg2] : memref<?xf32>
    }
    return
  }
}
