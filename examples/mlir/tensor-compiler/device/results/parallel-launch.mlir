#map = affine_map<(d0)[s0, s1] -> ((d0 - s0) ceildiv s1)>
#map1 = affine_map<(d0)[s0, s1] -> (d0 * s0 + s1)>
module {
  func.func @parallel(%arg0: memref<10xf32>, %arg1: memref<10xf32>) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c3 = arith.constant 3 : index
    %c4 = arith.constant 4 : index
    %c10 = arith.constant 10 : index
    %cst = arith.constant 1.000000e+00 : f32
    %cst_0 = arith.constant 2.000000e+00 : f32
    %c1_1 = arith.constant 1 : index
    %0 = affine.apply #map(%c3)[%c0, %c1]
    %1 = affine.apply #map(%c4)[%c0, %c1]
    gpu.launch blocks(%arg2, %arg3, %arg4) in (%arg8 = %0, %arg9 = %c1_1, %arg10 = %c1_1) threads(%arg5, %arg6, %arg7) in (%arg11 = %1, %arg12 = %c1_1, %arg13 = %c1_1) {
      %2 = affine.apply #map1(%arg2)[%c1, %c0]
      %3 = affine.apply #map1(%arg5)[%c1, %c0]
      %4 = arith.muli %2, %c4 : index
      %5 = arith.addi %4, %3 : index
      %6 = arith.cmpi ult, %5, %c10 : index
      scf.if %6 {
        %7 = memref.load %arg0[%5] : memref<10xf32>
        %8 = arith.addf %7, %cst : f32
        %9 = arith.mulf %8, %cst_0 : f32
        memref.store %9, %arg1[%5] : memref<10xf32>
      }
      gpu.terminator
    } {SCFToGPU_visited}
    return
  }
}
