module {
  func.func @forall(%arg0: memref<10xf32>, %arg1: memref<10xf32>) {
    %c4 = arith.constant 4 : index
    %c10 = arith.constant 10 : index
    %cst = arith.constant 1.000000e+00 : f32
    %cst_0 = arith.constant 2.000000e+00 : f32
    %c1 = arith.constant 1 : index
    %c6 = arith.constant 6 : index
    %c1_1 = arith.constant 1 : index
    %c1_2 = arith.constant 1 : index
    %c3 = arith.constant 3 : index
    %c1_3 = arith.constant 1 : index
    %c1_4 = arith.constant 1 : index
    gpu.launch blocks(%arg2, %arg3, %arg4) in (%arg8 = %c3, %arg9 = %c1_3, %arg10 = %c1_4) threads(%arg5, %arg6, %arg7) in (%arg11 = %c6, %arg12 = %c1_1, %arg13 = %c1_2) {
      %c0 = arith.constant 0 : index
      %c0_5 = arith.constant 0 : index
      %block_id_x = gpu.block_id  x
      %block_id_y = gpu.block_id  y
      %block_id_z = gpu.block_id  z
      %thread_id_x = gpu.thread_id  x
      %thread_id_y = gpu.thread_id  y
      %thread_id_z = gpu.thread_id  z
      %c4_6 = arith.constant 4 : index
      %0 = arith.cmpi ult, %thread_id_x, %c4_6 : index
      scf.if %0 {
        %1 = arith.muli %block_id_x, %c4 : index
        %2 = arith.addi %1, %thread_id_x : index
        %3 = arith.cmpi ult, %2, %c10 : index
        scf.if %3 {
          %4 = memref.load %arg0[%2] : memref<10xf32>
          %5 = arith.addf %4, %cst : f32
          %6 = arith.mulf %5, %cst_0 : f32
          memref.store %6, %arg1[%2] : memref<10xf32>
        }
      }
      gpu.terminator
    }
    return
  }
}
