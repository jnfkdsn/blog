// IR only. Conflicting writes. Do not execute.
module {
  func.func @sum(%arg0: memref<2x3xi32>, %arg1: memref<3xi32>) -> memref<3xi32> {
    %c0 = arith.constant 0 : index
    %c2 = arith.constant 2 : index
    %c1 = arith.constant 1 : index
    %c3 = arith.constant 3 : index
    scf.parallel (%arg2, %arg3) = (%c0, %c0) to (%c2, %c3) step (%c1, %c1) {
      %0 = memref.load %arg0[%arg2, %arg3] : memref<2x3xi32>
      %1 = memref.load %arg1[%arg3] : memref<3xi32>
      %2 = arith.addi %1, %0 : i32
      memref.store %2, %arg1[%arg3] : memref<3xi32>
      scf.reduce
    }
    return %arg1 : memref<3xi32>
  }
}
