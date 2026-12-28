module attributes {gpu.container_module} {
  func.func @exchange(%arg0: memref<?xf32>, %arg1: memref<?xf32>) attributes {llvm.emit_c_interface} {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c4 = arith.constant 4 : index
    %cst = arith.constant 0.000000e+00 : f32
    %dim = memref.dim %arg0, %c0 : memref<?xf32>
    %0 = arith.cmpi ugt, %dim, %c0 : index
    scf.if %0 {
      %cast = memref.cast %arg0 : memref<?xf32> to memref<*xf32>
      %cast_0 = memref.cast %arg1 : memref<?xf32> to memref<*xf32>
      gpu.host_register %cast : memref<*xf32>
      gpu.host_register %cast_0 : memref<*xf32>
      %1 = arith.ceildivui %dim, %c4 : index
      %2 = gpu.wait async
      %memref, %asyncToken = gpu.alloc async [%2] (%dim) : memref<?xf32>
      %memref_1, %asyncToken_2 = gpu.alloc async [%asyncToken] (%dim) : memref<?xf32>
      %3 = gpu.memcpy async [%asyncToken_2] %memref, %arg0 : memref<?xf32>, memref<?xf32>
      %4 = gpu.launch_func async [%3] @exchange_kernel::@exchange_kernel blocks in (%1, %c1, %c1) threads in (%c4, %c1, %c1)  args(%dim : index, %memref : memref<?xf32>, %cst : f32, %c1 : index, %c4 : index, %memref_1 : memref<?xf32>)
      %5 = gpu.memcpy async [%4] %arg1, %memref_1 : memref<?xf32>, memref<?xf32>
      %6 = gpu.dealloc async [%5] %memref : memref<?xf32>
      %7 = gpu.dealloc async [%6] %memref_1 : memref<?xf32>
      gpu.wait [%7]
      gpu.host_unregister %cast : memref<*xf32>
      gpu.host_unregister %cast_0 : memref<*xf32>
    }
    return
  }
  gpu.module @exchange_kernel [#nvvm.target<chip = "sm_80", features = "+ptx70">] {
    gpu.func @exchange_kernel(%arg0: index, %arg1: memref<?xf32>, %arg2: f32, %arg3: index, %arg4: index, %arg5: memref<?xf32>) workgroup(%arg6 : memref<4xf32, #gpu.address_space<workgroup>>) kernel attributes {known_block_size = array<i32: 4, 1, 1>} {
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
      %0 = arith.muli %block_id_x, %block_dim_x : index
      %1 = arith.addi %0, %thread_id_x : index
      %2 = arith.cmpi ult, %1, %arg0 : index
      %3 = scf.if %2 -> (f32) {
        %4 = memref.load %arg1[%1] : memref<?xf32>
        scf.yield %4 : f32
      } else {
        scf.yield %arg2 : f32
      }
      memref.store %3, %arg6[%thread_id_x] : memref<4xf32, #gpu.address_space<workgroup>>
      gpu.barrier
      scf.if %2 {
        %4 = arith.addi %thread_id_x, %arg3 : index
        %5 = arith.remui %4, %arg4 : index
        %6 = memref.load %arg6[%5] : memref<4xf32, #gpu.address_space<workgroup>>
        memref.store %6, %arg5[%1] : memref<?xf32>
      }
      gpu.return
    }
  }
}
