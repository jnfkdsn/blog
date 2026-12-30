#loc = loc("source.mlir":1:1)
module {
  func.func @mt_compute(%arg0: memref<4x3xf32> loc("source.mlir":1:1), %arg1: memref<2x3xf32> loc("source.mlir":1:1), %arg2: memref<4x2xf32> loc("source.mlir":1:1), %arg3: memref<4x2xf32> loc("source.mlir":1:1)) attributes {llvm.emit_c_interface} {
    %cst = arith.constant 0.000000e+00 : f32 loc(#loc1)
    %c0 = arith.constant 0 : index loc(#loc1)
    %c1 = arith.constant 1 : index loc(#loc1)
    %c4 = arith.constant 4 : index loc(#loc1)
    scf.for %arg4 = %c0 to %c4 step %c1 {
      %c2 = arith.constant 2 : index loc(#loc1)
      scf.for %arg5 = %c0 to %c2 step %c1 {
        %c0_3 = arith.constant 0 : index loc(#loc1)
        %c3 = arith.constant 3 : index loc(#loc1)
        %c1_4 = arith.constant 1 : index loc(#loc1)
        %0 = scf.for %arg6 = %c0_3 to %c3 step %c1_4 iter_args(%arg7 = %cst) -> (f32) {
          %1 = memref.load %arg0[%arg4, %arg6] : memref<4x3xf32> loc(#loc1)
          %2 = memref.load %arg1[%arg5, %arg6] : memref<2x3xf32> loc(#loc1)
          %3 = arith.mulf %1, %2 : f32 loc(#loc1)
          %4 = arith.addf %arg7, %3 : f32 loc(#loc1)
          scf.yield %4 : f32 loc(#loc1)
        } loc(#loc1)
        memref.store %0, %arg2[%arg4, %arg5] : memref<4x2xf32> loc(#loc1)
      } loc(#loc1)
    } loc(#loc1)
    %c0_0 = arith.constant 0 : index loc(#loc2)
    %c1_1 = arith.constant 1 : index loc(#loc2)
    %c4_2 = arith.constant 4 : index loc(#loc2)
    scf.for %arg4 = %c0_0 to %c4_2 step %c1_1 {
      %c2 = arith.constant 2 : index loc(#loc2)
      scf.for %arg5 = %c0_0 to %c2 step %c1_1 {
        %0 = memref.load %arg2[%arg4, %arg5] : memref<4x2xf32> loc(#loc2)
        memref.store %0, %arg3[%arg4, %arg5] : memref<4x2xf32> loc(#loc2)
      } loc(#loc2)
    } loc(#loc2)
    return loc(#loc2)
  } loc(#loc)
} loc(#loc)
#loc1 = loc("batch.py:22")
#loc2 = loc("source.mlir":4:3)
