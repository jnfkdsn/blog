#blocked = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [2, 16], warpsPerCTA = [4, 1], order = [1, 0]}>
#linear = #ttg.linear<{register = [[0, 1], [0, 2], [0, 4], [0, 8], [0, 16]], lane = [[1, 0], [2, 0], [4, 0], [8, 0], [0, 32]], warp = [[16, 0], [32, 0]], block = []}>
#shared = #ttg.nvmma_shared<{swizzlingByteWidth = 64, transposed = false, elementBitWidth = 16}>
#shared1 = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16}>
#smem = #ttg.shared_memory
#tmem = #ttng.tensor_memory_encoding<blockM = 64, blockN = 64, colStride = 1>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:100", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @gemm(%arg0: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %arg1: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %arg2: !tt.ptr<f32> {tt.divisibility = 16 : i32}) attributes {noinline = false} {
    %cst = arith.constant dense<0.000000e+00> : tensor<64x64xf32, #linear>
    %true = arith.constant true
    %c0_i32 = arith.constant 0 : i32
    %c1_i64 = arith.constant 1 : i64
    %c256_i64 = arith.constant 256 : i64
    %c256_i32 = arith.constant 256 : i32
    %c64_i32 = arith.constant 64 : i32
    %c64_i64 = arith.constant 64 : i64
    %c32_i32 = arith.constant 32 : i32
    %cst_0 = arith.constant dense<64> : tensor<64x1xi32, #blocked>
    %false = arith.constant false
    %0 = tt.make_tensor_descriptor %arg0, [%c64_i32, %c256_i32], [%c256_i64, %c1_i64] : <f16>, <64x32xf16, #shared>
    %1 = tt.make_tensor_descriptor %arg1, [%c256_i32, %c64_i32], [%c64_i64, %c1_i64] : <f16>, <32x64xf16, #shared1>
    %result = ttng.tmem_alloc : () -> !ttg.memdesc<1x64x64xf32, #tmem, #ttng.tensor_memory, mutable>
    %2 = nvws.aref.create %result : <[!ttg.memdesc<1x64x64xf32, #tmem, #ttng.tensor_memory, mutable>]>
    %buffers, %token = nvws.aref.put.enter %2 : <[!ttg.memdesc<1x64x64xf32, #tmem, #ttng.tensor_memory, mutable>]> -> !ttg.memdesc<64x64xf32, #tmem, #ttng.tensor_memory, mutable, 1x64x64>, !ttg.async.token
    %3 = nvws.aref.buffer %2, %token : <[!ttg.memdesc<1x64x64xf32, #tmem, #ttng.tensor_memory, mutable>]>, !ttg.async.token -> !ttg.memdesc<64x64xf32, #tmem, #ttng.tensor_memory, mutable, 1x64x64>
    %4 = ttng.tmem_store %cst, %3[], %true : tensor<64x64xf32, #linear> -> !ttg.memdesc<64x64xf32, #tmem, #ttng.tensor_memory, mutable, 1x64x64>
    %5 = ttg.local_alloc : () -> !ttg.memdesc<1x64x32xf16, #shared, #smem, mutable>
    %6 = nvws.aref.create %5 : <[!ttg.memdesc<1x64x32xf16, #shared, #smem, mutable>]>
    %7 = ttg.local_alloc : () -> !ttg.memdesc<1x32x64xf16, #shared1, #smem, mutable>
    %8 = nvws.aref.create %7 : <[!ttg.memdesc<1x32x64xf16, #shared1, #smem, mutable>]>
    %9:2 = scf.for %arg3 = %c0_i32 to %c256_i32 step %c32_i32 iter_args(%arg4 = %false, %arg5 = %token) -> (i1, !ttg.async.token)  : i32 {
      %buffers_5, %token_6 = nvws.aref.put.enter %6 {loop.cluster = 2 : i32, loop.stage = 0 : i32, ttg.partition = array<i32: 2>} : <[!ttg.memdesc<1x64x32xf16, #shared, #smem, mutable>]> -> !ttg.memdesc<64x32xf16, #shared, #smem, mutable, 1x64x32>, !ttg.async.token
      nvws.descriptor_load %0[%c0_i32, %arg3] 4096 %buffers_5 {loop.cluster = 2 : i32, loop.stage = 0 : i32, ttg.partition = array<i32: 2>} : !tt.tensordesc<64x32xf16, #shared>, i32, i32, !ttg.memdesc<64x32xf16, #shared, #smem, mutable, 1x64x32>
      nvws.aref.put.exit %6, %token_6 [#nvws.async_op<tma_load>] {loop.cluster = 2 : i32, loop.stage = 0 : i32, ttg.partition = array<i32: 2>} : <[!ttg.memdesc<1x64x32xf16, #shared, #smem, mutable>]>, !ttg.async.token
      %buffers_7, %token_8 = nvws.aref.put.enter %8 {loop.cluster = 2 : i32, loop.stage = 0 : i32, ttg.partition = array<i32: 2>} : <[!ttg.memdesc<1x32x64xf16, #shared1, #smem, mutable>]> -> !ttg.memdesc<32x64xf16, #shared1, #smem, mutable, 1x32x64>, !ttg.async.token
      nvws.descriptor_load %1[%arg3, %c0_i32] 4096 %buffers_7 {loop.cluster = 2 : i32, loop.stage = 0 : i32, ttg.partition = array<i32: 2>} : !tt.tensordesc<32x64xf16, #shared1>, i32, i32, !ttg.memdesc<32x64xf16, #shared1, #smem, mutable, 1x32x64>
      nvws.aref.put.exit %8, %token_8 [#nvws.async_op<tma_load>] {loop.cluster = 2 : i32, loop.stage = 0 : i32, ttg.partition = array<i32: 2>} : <[!ttg.memdesc<1x32x64xf16, #shared1, #smem, mutable>]>, !ttg.async.token
      %buffers_9, %token_10 = nvws.aref.get.enter %6 {loop.cluster = 0 : i32, loop.stage = 2 : i32, ttg.partition = array<i32: 1>} : <[!ttg.memdesc<1x64x32xf16, #shared, #smem, mutable>]> -> !ttg.memdesc<64x32xf16, #shared, #smem, 1x64x32>, !ttg.async.token
      %buffers_11, %token_12 = nvws.aref.get.enter %8 {loop.cluster = 0 : i32, loop.stage = 2 : i32, ttg.partition = array<i32: 1>} : <[!ttg.memdesc<1x32x64xf16, #shared1, #smem, mutable>]> -> !ttg.memdesc<32x64xf16, #shared1, #smem, 1x32x64>, !ttg.async.token
      %22 = nvws.aref.buffer %2, %arg5 {loop.cluster = 0 : i32, loop.stage = 2 : i32, ttg.partition = array<i32: 1>} : <[!ttg.memdesc<1x64x64xf32, #tmem, #ttng.tensor_memory, mutable>]>, !ttg.async.token -> !ttg.memdesc<64x64xf32, #tmem, #ttng.tensor_memory, mutable, 1x64x64>
      %23 = ttng.tc_gen5_mma %buffers_9, %buffers_11, %22[], %arg4, %true {loop.cluster = 0 : i32, loop.stage = 2 : i32, tt.self_latency = 0 : i32, ttg.partition = array<i32: 1>} : !ttg.memdesc<64x32xf16, #shared, #smem, 1x64x32>, !ttg.memdesc<32x64xf16, #shared1, #smem, 1x32x64>, !ttg.memdesc<64x64xf32, #tmem, #ttng.tensor_memory, mutable, 1x64x64>
      nvws.aref.get.exit %8, %token_12 [#nvws.async_op<tc5mma>] {loop.cluster = 0 : i32, loop.stage = 2 : i32, ttg.partition = array<i32: 1>} : <[!ttg.memdesc<1x32x64xf16, #shared1, #smem, mutable>]>, !ttg.async.token
      nvws.aref.get.exit %6, %token_10 [#nvws.async_op<tc5mma>] {loop.cluster = 0 : i32, loop.stage = 2 : i32, ttg.partition = array<i32: 1>} : <[!ttg.memdesc<1x64x32xf16, #shared, #smem, mutable>]>, !ttg.async.token
      scf.yield {ttg.partition = array<i32: 1, 2>} %true, %arg5 : i1, !ttg.async.token
    } {tt.scheduled_max_stage = 2 : i32, tt.warp_specialize, ttg.partition = array<i32: 1, 2>, ttg.partition.outputs = [array<i32: 1>, array<i32: 1>], ttg.partition.stages = [0 : i32, 1 : i32, 0 : i32], ttg.warp_specialize.tag = 0 : i32}
    nvws.aref.put.exit %2, %9#1 [#nvws.async_op<tc5mma>] {ttg.partition = array<i32: 1>, ttg.warp_specialize.tag = 0 : i32} : <[!ttg.memdesc<1x64x64xf32, #tmem, #ttng.tensor_memory, mutable>]>, !ttg.async.token
    %buffers_1, %token_2 = nvws.aref.get.enter %2 : <[!ttg.memdesc<1x64x64xf32, #tmem, #ttng.tensor_memory, mutable>]> -> !ttg.memdesc<64x64xf32, #tmem, #ttng.tensor_memory, mutable, 1x64x64>, !ttg.async.token
    %10 = nvws.aref.buffer %2, %token_2 : <[!ttg.memdesc<1x64x64xf32, #tmem, #ttng.tensor_memory, mutable>]>, !ttg.async.token -> !ttg.memdesc<64x64xf32, #tmem, #ttng.tensor_memory, mutable, 1x64x64>
    %result_3, %token_4 = ttng.tmem_load %10[] : !ttg.memdesc<64x64xf32, #tmem, #ttng.tensor_memory, mutable, 1x64x64> -> tensor<64x64xf32, #linear>
    nvws.aref.get.exit %2, %token_2 [#nvws.async_op<none>] : <[!ttg.memdesc<1x64x64xf32, #tmem, #ttng.tensor_memory, mutable>]>, !ttg.async.token
    %11 = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 1, parent = #blocked}>>
    %12 = tt.expand_dims %11 {axis = 1 : i32} : tensor<64xi32, #ttg.slice<{dim = 1, parent = #blocked}>> -> tensor<64x1xi32, #blocked>
    %13 = arith.muli %12, %cst_0 : tensor<64x1xi32, #blocked>
    %14 = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 0, parent = #blocked}>>
    %15 = tt.expand_dims %14 {axis = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 0, parent = #blocked}>> -> tensor<1x64xi32, #blocked>
    %16 = tt.broadcast %13 : tensor<64x1xi32, #blocked> -> tensor<64x64xi32, #blocked>
    %17 = tt.broadcast %15 : tensor<1x64xi32, #blocked> -> tensor<64x64xi32, #blocked>
    %18 = arith.addi %16, %17 : tensor<64x64xi32, #blocked>
    %19 = tt.splat %arg2 : !tt.ptr<f32> -> tensor<64x64x!tt.ptr<f32>, #blocked>
    %20 = tt.addptr %19, %18 : tensor<64x64x!tt.ptr<f32>, #blocked>, tensor<64x64xi32, #blocked>
    %21 = ttg.convert_layout %result_3 : tensor<64x64xf32, #linear> -> tensor<64x64xf32, #blocked>
    tt.store %20, %21 : tensor<64x64x!tt.ptr<f32>, #blocked>
    tt.return
  }
}

