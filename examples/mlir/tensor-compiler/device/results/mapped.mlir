module {
  func.func @parallel(%arg0: memref<10xf32>, %arg1: memref<10xf32>) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c3 = arith.constant 3 : index
    %c4 = arith.constant 4 : index
    %c10 = arith.constant 10 : index
    %cst = arith.constant 1.000000e+00 : f32
    %cst_0 = arith.constant 2.000000e+00 : f32
    scf.parallel (%arg2) = (%c0) to (%c3) step (%c1) {
      scf.parallel (%arg3) = (%c0) to (%c4) step (%c1) {
        %0 = arith.muli %arg2, %c4 : index
        %1 = arith.addi %0, %arg3 : index
        %2 = arith.cmpi ult, %1, %c10 : index
        scf.if %2 {
          %3 = memref.load %arg0[%1] : memref<10xf32>
          %4 = arith.addf %3, %cst : f32
          %5 = arith.mulf %4, %cst_0 : f32
          memref.store %5, %arg1[%1] : memref<10xf32>
        }
        scf.reduce
      } {mapping = [#gpu.loop_dim_map<processor = thread_x, map = (d0) -> (d0), bound = (d0) -> (d0)>]}
      scf.reduce
    } {mapping = [#gpu.loop_dim_map<processor = block_x, map = (d0) -> (d0), bound = (d0) -> (d0)>]}
    return
  }
}
