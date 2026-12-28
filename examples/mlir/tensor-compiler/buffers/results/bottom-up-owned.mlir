module {
  func.func @step(%arg0: memref<2x2xf32>) -> memref<2x2xf32> {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %cst = arith.constant 1.000000e+00 : f32
    scf.for %arg1 = %c0 to %c2 step %c1 {
      scf.for %arg2 = %c0 to %c2 step %c1 {
        %0 = memref.load %arg0[%arg1, %arg2] : memref<2x2xf32>
        %1 = arith.addf %0, %cst : f32
        memref.store %1, %arg0[%arg1, %arg2] : memref<2x2xf32>
      }
    }
    %alloc = memref.alloc() : memref<2x2xf32>
    memref.copy %arg0, %alloc : memref<2x2xf32> to memref<2x2xf32>
    return %alloc : memref<2x2xf32>
  }
  func.func @witness(%arg0: memref<2x2xf32>) -> (memref<2x2xf32>, f32) {
    %cst = arith.constant 1.000000e+00 : f32
    %c2 = arith.constant 2 : index
    %c1 = arith.constant 1 : index
    %c0 = arith.constant 0 : index
    %alloc = memref.alloc() {alignment = 64 : i64} : memref<2x2xf32>
    memref.copy %arg0, %alloc : memref<2x2xf32> to memref<2x2xf32>
    scf.for %arg1 = %c0 to %c2 step %c1 {
      scf.for %arg2 = %c0 to %c2 step %c1 {
        %1 = memref.load %alloc[%arg1, %arg2] : memref<2x2xf32>
        %2 = arith.addf %1, %cst : f32
        memref.store %2, %alloc[%arg1, %arg2] : memref<2x2xf32>
      }
    }
    %0 = memref.load %arg0[%c0, %c0] : memref<2x2xf32>
    return %alloc, %0 : memref<2x2xf32>, f32
  }
  func.func @fork(%arg0: memref<2x2xf32>, %arg1: f32) -> (memref<2x2xf32>, memref<2x2xf32>) {
    %cst = arith.constant 1.000000e+00 : f32
    %c2 = arith.constant 2 : index
    %c1 = arith.constant 1 : index
    %c0 = arith.constant 0 : index
    %alloc = memref.alloc() {alignment = 64 : i64} : memref<2x2xf32>
    memref.copy %arg0, %alloc : memref<2x2xf32> to memref<2x2xf32>
    scf.for %arg2 = %c0 to %c2 step %c1 {
      scf.for %arg3 = %c0 to %c2 step %c1 {
        %0 = memref.load %alloc[%arg2, %arg3] : memref<2x2xf32>
        %1 = arith.addf %0, %cst : f32
        memref.store %1, %alloc[%arg2, %arg3] : memref<2x2xf32>
      }
    }
    linalg.fill ins(%arg1 : f32) outs(%arg0 : memref<2x2xf32>)
    %alloc_0 = memref.alloc() : memref<2x2xf32>
    memref.copy %arg0, %alloc_0 : memref<2x2xf32> to memref<2x2xf32>
    return %alloc, %alloc_0 : memref<2x2xf32>, memref<2x2xf32>
  }
}
