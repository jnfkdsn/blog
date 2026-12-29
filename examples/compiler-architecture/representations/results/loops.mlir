module {
  func.func @row(%arg0: memref<2x2xf32>, %arg1: memref<2xf32>, %arg2: memref<2x2xf32>) attributes {llvm.emit_c_interface} {
    %c0 = arith.constant 0 : index
    %c2 = arith.constant 2 : index
    %c1 = arith.constant 1 : index
    scf.for %arg3 = %c0 to %c2 step %c1 {
      scf.for %arg4 = %c0 to %c2 step %c1 {
        %0 = memref.load %arg0[%arg3, %arg4] : memref<2x2xf32>
        %1 = memref.load %arg1[%arg3] : memref<2xf32>
        %2 = arith.addf %0, %1 : f32
        memref.store %2, %arg2[%arg3, %arg4] : memref<2x2xf32>
      }
    }
    return
  }
  func.func @column(%arg0: memref<2x2xf32>, %arg1: memref<2xf32>, %arg2: memref<2x2xf32>) attributes {llvm.emit_c_interface} {
    %c0 = arith.constant 0 : index
    %c2 = arith.constant 2 : index
    %c1 = arith.constant 1 : index
    scf.for %arg3 = %c0 to %c2 step %c1 {
      scf.for %arg4 = %c0 to %c2 step %c1 {
        %0 = memref.load %arg0[%arg3, %arg4] : memref<2x2xf32>
        %1 = memref.load %arg1[%arg4] : memref<2xf32>
        %2 = arith.addf %0, %1 : f32
        memref.store %2, %arg2[%arg3, %arg4] : memref<2x2xf32>
      }
    }
    return
  }
}
