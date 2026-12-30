module attributes {gpu.container_module} {
  func.func @dot(%arg0: memref<2x3xf32>, %arg1: memref<3x5xf32>, %arg2: memref<2x5xf32>) attributes {llvm.emit_c_interface} {
    %c3 = arith.constant 3 : index
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %c5 = arith.constant 5 : index
    %c8 = arith.constant 8 : index
    %cst = arith.constant 0.000000e+00 : f32
    gpu.launch_func  @dot_kernel::@dot_kernel blocks in (%c2, %c1, %c1) threads in (%c8, %c1, %c1)  args(%arg0 : memref<2x3xf32>, %arg1 : memref<3x5xf32>, %arg2 : memref<2x5xf32>)
    return
  }
  gpu.module @dot_kernel {
    gpu.func @dot_kernel(%arg0: memref<2x3xf32>, %arg1: memref<3x5xf32>, %arg2: memref<2x5xf32>) kernel attributes {known_block_size = array<i32: 8, 1, 1>, known_grid_size = array<i32: 2, 1, 1>} {
      %block_id_x = gpu.block_id  x
      %block_id_y = gpu.block_id  y
      %block_id_z = gpu.block_id  z
      %thread_id_x = gpu.thread_id  x
      %thread_id_y = gpu.thread_id  y
      %thread_id_z = gpu.thread_id  z
      %grid_dim_x = gpu.grid_dim  x
      %grid_dim_y = gpu.grid_dim  y
      %grid_dim_z = gpu.grid_dim  z
      %block_dim_x = gpu.block_dim  x
      %block_dim_y = gpu.block_dim  y
      %block_dim_z = gpu.block_dim  z
      %c5 = arith.constant 5 : index
      %c0 = arith.constant 0 : index
      %c3 = arith.constant 3 : index
      %c1 = arith.constant 1 : index
      %cst = arith.constant 0.000000e+00 : f32
      %0 = arith.cmpi ult, %thread_id_x, %c5 : index
      scf.if %0 {
        %1 = scf.for %arg3 = %c0 to %c3 step %c1 iter_args(%arg4 = %cst) -> (f32) {
          %2 = memref.load %arg0[%block_id_x, %arg3] : memref<2x3xf32>
          %3 = memref.load %arg1[%arg3, %thread_id_x] : memref<3x5xf32>
          %4 = arith.mulf %2, %3 : f32
          %5 = arith.addf %arg4, %4 : f32
          scf.yield %5 : f32
        }
        memref.store %1, %arg2[%block_id_x, %thread_id_x] : memref<2x5xf32>
      }
      gpu.return
    }
  }
}
