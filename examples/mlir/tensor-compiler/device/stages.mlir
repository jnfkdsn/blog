// One block of four threads, 12 aligned, contiguous elements per array.
// Rotate three complete rows through two workgroup buffers.
// Device-only example. No host launches this kernel.
module attributes {gpu.container_module} {
  gpu.module @two_slots {
    gpu.func @rows(%x: memref<12xf32>, %y: memref<12xf32>)
      workgroup(%s: memref<8xf32, 3>) kernel attributes {known_block_size = array<i32: 4, 1, 1>} {
      %c1 = arith.constant 1 : index
      %c4 = arith.constant 4 : index
      %c8 = arith.constant 8 : index
      %t = gpu.thread_id x
      %i1 = arith.addi %t, %c4 : index
      %i2 = arith.addi %t, %c8 : index
      %next = arith.addi %t, %c1 : index
      %j = arith.remui %next, %c4 : index
      %j1 = arith.addi %j, %c4 : index

      %a = nvgpu.device_async_copy %x[%t], %s[%t], 1 : memref<12xf32> to memref<8xf32, 3>
      %g0 = nvgpu.device_async_create_group %a
      %b = nvgpu.device_async_copy %x[%i1], %s[%i1], 1 : memref<12xf32> to memref<8xf32, 3>
      %g1 = nvgpu.device_async_create_group %b
      nvgpu.device_async_wait %g0 {numGroups = 1 : i32}
      gpu.barrier
      %v0 = memref.load %s[%j] : memref<8xf32, 3>
      memref.store %v0, %y[%t] : memref<12xf32>
      gpu.barrier

      %c = nvgpu.device_async_copy %x[%i2], %s[%t], 1 : memref<12xf32> to memref<8xf32, 3>
      %g2 = nvgpu.device_async_create_group %c
      nvgpu.device_async_wait %g1 {numGroups = 1 : i32}
      gpu.barrier
      %v1 = memref.load %s[%j1] : memref<8xf32, 3>
      memref.store %v1, %y[%i1] : memref<12xf32>

      nvgpu.device_async_wait %g2 {numGroups = 0 : i32}
      gpu.barrier
      %v2 = memref.load %s[%j] : memref<8xf32, 3>
      memref.store %v2, %y[%i2] : memref<12xf32>
      gpu.return
    }
  }
}
