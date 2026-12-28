module {
  func.func @forall(%arg0: memref<10xf32>, %arg1: memref<10xf32>) {
    %c4 = arith.constant 4 : index
    %c10 = arith.constant 10 : index
    %cst = arith.constant 1.000000e+00 : f32
    %cst_0 = arith.constant 2.000000e+00 : f32
    %c1 = arith.constant 1 : index
    %c4_1 = arith.constant 4 : index
    %c1_2 = arith.constant 1 : index
    %c1_3 = arith.constant 1 : index
    %c3 = arith.constant 3 : index
    %c1_4 = arith.constant 1 : index
    %c1_5 = arith.constant 1 : index
    gpu.launch blocks(%arg2, %arg3, %arg4) in (%arg8 = %c3, %arg9 = %c1_4, %arg10 = %c1_5) threads(%arg5, %arg6, %arg7) in (%arg11 = %c4_1, %arg12 = %c1_2, %arg13 = %c1_3) {
      %c0 = arith.constant 0 : index
      %c0_6 = arith.constant 0 : index
      %block_id_x = gpu.block_id  x
      %block_id_y = gpu.block_id  y
      %block_id_z = gpu.block_id  z
      %thread_id_x = gpu.thread_id  x
      %thread_id_y = gpu.thread_id  y
      %thread_id_z = gpu.thread_id  z
      %0 = arith.muli %block_id_x, %c4 : index
      %1 = arith.addi %0, %thread_id_x : index
      %2 = arith.cmpi ult, %1, %c10 : index
      scf.if %2 {
        %3 = memref.load %arg0[%1] : memref<10xf32>
        %4 = arith.addf %3, %cst : f32
        %5 = arith.mulf %4, %cst_0 : f32
        memref.store %5, %arg1[%1] : memref<10xf32>
      }
      gpu.terminator
    }
    return
  }
}
