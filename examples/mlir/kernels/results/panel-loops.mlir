module {
  func.func @plain(%arg0: memref<2x?xf32>, %arg1: memref<?x4xf32>, %arg2: memref<2x4xf32>) attributes {llvm.emit_c_interface} {
    %c4 = arith.constant 4 : index
    %c2 = arith.constant 2 : index
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %dim = memref.dim %arg0, %c1 : memref<2x?xf32>
    scf.for %arg3 = %c0 to %c2 step %c1 {
      scf.for %arg4 = %c0 to %c4 step %c1 {
        scf.for %arg5 = %c0 to %dim step %c1 {
          %0 = memref.load %arg0[%arg3, %arg5] : memref<2x?xf32>
          %1 = memref.load %arg1[%arg5, %arg4] : memref<?x4xf32>
          %2 = memref.load %arg2[%arg3, %arg4] : memref<2x4xf32>
          %3 = arith.mulf %0, %1 : f32
          %4 = arith.addf %2, %3 : f32
          memref.store %4, %arg2[%arg3, %arg4] : memref<2x4xf32>
        }
      }
    }
    return
  }
  func.func @single(%arg0: memref<2x?xf32>, %arg1: memref<?x4xf32>, %arg2: memref<2x4xf32>) attributes {llvm.emit_c_interface} {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %dim = memref.dim %arg0, %c1 : memref<2x?xf32>
    scf.for %arg3 = %c0 to %c2 step %c1 {
      %0 = vector.load %arg2[%arg3, %c0] : memref<2x4xf32>, vector<4xf32>
      %1 = scf.for %arg4 = %c0 to %dim step %c2 iter_args(%arg5 = %0) -> (vector<4xf32>) {
        %2 = arith.addi %arg4, %c2 : index
        %3 = arith.minui %2, %dim : index
        %4 = scf.for %arg6 = %arg4 to %3 step %c1 iter_args(%arg7 = %arg5) -> (vector<4xf32>) {
          %5 = vector.load %arg1[%arg6, %c0] : memref<?x4xf32>, vector<4xf32>
          %6 = memref.load %arg0[%arg3, %arg6] : memref<2x?xf32>
          %7 = vector.splat %6 : vector<4xf32>
          %8 = arith.mulf %7, %5 : vector<4xf32>
          %9 = arith.addf %arg7, %8 : vector<4xf32>
          scf.yield %9 : vector<4xf32>
        }
        scf.yield %4 : vector<4xf32>
      }
      vector.store %1, %arg2[%arg3, %c0] : memref<2x4xf32>, vector<4xf32>
    }
    return
  }
  func.func @pair(%arg0: memref<2x?xf32>, %arg1: memref<?x4xf32>, %arg2: memref<2x4xf32>) attributes {llvm.emit_c_interface} {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %dim = memref.dim %arg0, %c1 : memref<2x?xf32>
    %0 = vector.load %arg2[%c0, %c0] : memref<2x4xf32>, vector<4xf32>
    %1 = vector.load %arg2[%c1, %c0] : memref<2x4xf32>, vector<4xf32>
    %2:2 = scf.for %arg3 = %c0 to %dim step %c2 iter_args(%arg4 = %0, %arg5 = %1) -> (vector<4xf32>, vector<4xf32>) {
      %3 = arith.addi %arg3, %c2 : index
      %4 = arith.minui %3, %dim : index
      %5:2 = scf.for %arg6 = %arg3 to %4 step %c1 iter_args(%arg7 = %arg4, %arg8 = %arg5) -> (vector<4xf32>, vector<4xf32>) {
        %6 = vector.load %arg1[%arg6, %c0] : memref<?x4xf32>, vector<4xf32>
        %7 = memref.load %arg0[%c0, %arg6] : memref<2x?xf32>
        %8 = vector.splat %7 : vector<4xf32>
        %9 = arith.mulf %8, %6 : vector<4xf32>
        %10 = arith.addf %arg7, %9 : vector<4xf32>
        %11 = memref.load %arg0[%c1, %arg6] : memref<2x?xf32>
        %12 = vector.splat %11 : vector<4xf32>
        %13 = arith.mulf %12, %6 : vector<4xf32>
        %14 = arith.addf %arg8, %13 : vector<4xf32>
        scf.yield %10, %14 : vector<4xf32>, vector<4xf32>
      }
      scf.yield %5#0, %5#1 : vector<4xf32>, vector<4xf32>
    }
    vector.store %2#0, %arg2[%c0, %c0] : memref<2x4xf32>, vector<4xf32>
    vector.store %2#1, %arg2[%c1, %c0] : memref<2x4xf32>, vector<4xf32>
    return
  }
  func.func @columns(%arg0: memref<2x?xf32>, %arg1: memref<4x?xf32>, %arg2: memref<2x4xf32>) attributes {llvm.emit_c_interface} {
    %c3 = arith.constant 3 : index
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %dim = memref.dim %arg0, %c1 : memref<2x?xf32>
    %0 = vector.load %arg2[%c0, %c0] : memref<2x4xf32>, vector<4xf32>
    %1 = vector.load %arg2[%c1, %c0] : memref<2x4xf32>, vector<4xf32>
    %2:2 = scf.for %arg3 = %c0 to %dim step %c2 iter_args(%arg4 = %0, %arg5 = %1) -> (vector<4xf32>, vector<4xf32>) {
      %3 = arith.addi %arg3, %c2 : index
      %4 = arith.minui %3, %dim : index
      %5:2 = scf.for %arg6 = %arg3 to %4 step %c1 iter_args(%arg7 = %arg4, %arg8 = %arg5) -> (vector<4xf32>, vector<4xf32>) {
        %6 = memref.load %arg1[%c0, %arg6] : memref<4x?xf32>
        %7 = memref.load %arg1[%c1, %arg6] : memref<4x?xf32>
        %8 = memref.load %arg1[%c2, %arg6] : memref<4x?xf32>
        %9 = memref.load %arg1[%c3, %arg6] : memref<4x?xf32>
        %10 = vector.from_elements %6, %7, %8, %9 : vector<4xf32>
        %11 = memref.load %arg0[%c0, %arg6] : memref<2x?xf32>
        %12 = vector.splat %11 : vector<4xf32>
        %13 = arith.mulf %12, %10 : vector<4xf32>
        %14 = arith.addf %arg7, %13 : vector<4xf32>
        %15 = memref.load %arg0[%c1, %arg6] : memref<2x?xf32>
        %16 = vector.splat %15 : vector<4xf32>
        %17 = arith.mulf %16, %10 : vector<4xf32>
        %18 = arith.addf %arg8, %17 : vector<4xf32>
        scf.yield %14, %18 : vector<4xf32>, vector<4xf32>
      }
      scf.yield %5#0, %5#1 : vector<4xf32>, vector<4xf32>
    }
    vector.store %2#0, %arg2[%c0, %c0] : memref<2x4xf32>, vector<4xf32>
    vector.store %2#1, %arg2[%c1, %c0] : memref<2x4xf32>, vector<4xf32>
    return
  }
}
