#blocked = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [2, 16], warpsPerCTA = [4, 1], order = [1, 0]}>
#linear = #ttg.linear<{register = [[0, 1], [0, 2], [0, 4], [0, 8], [0, 16]], lane = [[1, 0], [2, 0], [4, 0], [8, 0], [0, 32]], warp = [[16, 0], [32, 0]], block = []}>
#shared = #ttg.nvmma_shared<{swizzlingByteWidth = 64, transposed = false, elementBitWidth = 16}>
#shared1 = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16}>
#shared2 = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#smem = #ttg.shared_memory
#tmem = #ttng.tensor_memory_encoding<blockM = 64, blockN = 64, colStride = 1>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:100", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @gemm(%arg0: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %arg1: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %arg2: !tt.ptr<f32> {tt.divisibility = 16 : i32}) attributes {noinline = false} {
    %false = arith.constant false
    %cst = arith.constant dense<64> : tensor<64x1xi32, #blocked>
    %c32_i32 = arith.constant 32 : i32
    %c64_i32 = arith.constant 64 : i32
    %c128_i32 = arith.constant 128 : i32
    %c0_i32 = arith.constant 0 : i32
    %true = arith.constant true
    %cst_0 = arith.constant dense<0.000000e+00> : tensor<64x64xf32, #linear>
    %c1_i32 = arith.constant 1 : i32
    %c256_i64 = arith.constant 256 : i64
    %c128_i64 = arith.constant 128 : i64
    %0 = ttg.global_scratch_alloc {alignment = 128 : i32, nbytes = 128 : i32} : !tt.ptr<i8>
    ttng.tensormap_create %0, %arg0, [%c32_i32, %c64_i32], [%c128_i32, %c64_i32], [%c256_i64], [%c1_i32, %c1_i32] {elem_type = 6 : i32, fill_mode = 0 : i32, interleave_layout = 0 : i32, swizzle_mode = 2 : i32} : (!tt.ptr<i8>, !tt.ptr<f16>, i32, i32, i32, i32, i64, i32, i32) -> ()
    ttng.tensormap_fenceproxy_acquire %0 : !tt.ptr<i8>
    %1 = ttng.reinterpret_tensor_descriptor %0 : !tt.ptr<i8> to !tt.tensordesc<64x32xf16, #shared>
    %2 = ttg.global_scratch_alloc {alignment = 128 : i32, nbytes = 128 : i32} : !tt.ptr<i8>
    ttng.tensormap_create %2, %arg1, [%c64_i32, %c32_i32], [%c64_i32, %c128_i32], [%c128_i64], [%c1_i32, %c1_i32] {elem_type = 6 : i32, fill_mode = 0 : i32, interleave_layout = 0 : i32, swizzle_mode = 3 : i32} : (!tt.ptr<i8>, !tt.ptr<f16>, i32, i32, i32, i32, i64, i32, i32) -> ()
    ttng.tensormap_fenceproxy_acquire %2 : !tt.ptr<i8>
    %3 = ttng.reinterpret_tensor_descriptor %2 : !tt.ptr<i8> to !tt.tensordesc<32x64xf16, #shared1>
    %result = ttng.tmem_alloc : () -> !ttg.memdesc<64x64xf32, #tmem, #ttng.tensor_memory, mutable>
    ttng.tmem_store %cst_0, %result, %true : tensor<64x64xf32, #linear> -> !ttg.memdesc<64x64xf32, #tmem, #ttng.tensor_memory, mutable>
    %4 = scf.for %arg3 = %c0_i32 to %c128_i32 step %c32_i32 iter_args(%arg4 = %false) -> (i1)  : i32 {
      %16 = ttg.local_alloc : () -> !ttg.memdesc<64x32xf16, #shared, #smem, mutable>
      %17 = ttg.local_alloc : () -> !ttg.memdesc<1xi64, #shared2, #smem, mutable>
      ttng.init_barrier %17, 1 : !ttg.memdesc<1xi64, #shared2, #smem, mutable>
      ttng.barrier_expect %17, 4096, %true : !ttg.memdesc<1xi64, #shared2, #smem, mutable>
      ttng.async_tma_copy_global_to_local %1[%c0_i32, %arg3] %16, %17, %true : !tt.tensordesc<64x32xf16, #shared>, !ttg.memdesc<1xi64, #shared2, #smem, mutable> -> !ttg.memdesc<64x32xf16, #shared, #smem, mutable>
      ttng.wait_barrier %17, %c0_i32 : !ttg.memdesc<1xi64, #shared2, #smem, mutable>
      ttng.inval_barrier %17 : !ttg.memdesc<1xi64, #shared2, #smem, mutable>
      %18 = ttg.local_alloc : () -> !ttg.memdesc<32x64xf16, #shared1, #smem, mutable>
      %19 = ttg.local_alloc : () -> !ttg.memdesc<1xi64, #shared2, #smem, mutable>
      ttng.init_barrier %19, 1 : !ttg.memdesc<1xi64, #shared2, #smem, mutable>
      ttng.barrier_expect %19, 4096, %true : !ttg.memdesc<1xi64, #shared2, #smem, mutable>
      ttng.async_tma_copy_global_to_local %3[%arg3, %c0_i32] %18, %19, %true : !tt.tensordesc<32x64xf16, #shared1>, !ttg.memdesc<1xi64, #shared2, #smem, mutable> -> !ttg.memdesc<32x64xf16, #shared1, #smem, mutable>
      ttng.wait_barrier %19, %c0_i32 : !ttg.memdesc<1xi64, #shared2, #smem, mutable>
      ttng.inval_barrier %19 : !ttg.memdesc<1xi64, #shared2, #smem, mutable>
      %20 = ttg.local_alloc : () -> !ttg.memdesc<1xi64, #shared2, #smem, mutable>
      ttng.init_barrier %20, 1 : !ttg.memdesc<1xi64, #shared2, #smem, mutable>
      ttng.tc_gen5_mma %16, %18, %result, %arg4, %true, %20[%true] {is_async} : !ttg.memdesc<64x32xf16, #shared, #smem, mutable>, !ttg.memdesc<32x64xf16, #shared1, #smem, mutable>, !ttg.memdesc<64x64xf32, #tmem, #ttng.tensor_memory, mutable>, !ttg.memdesc<1xi64, #shared2, #smem, mutable>
      ttng.wait_barrier %20, %c0_i32, %true : !ttg.memdesc<1xi64, #shared2, #smem, mutable>
      ttng.inval_barrier %20 : !ttg.memdesc<1xi64, #shared2, #smem, mutable>
      scf.yield %true : i1
    }
    %5 = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 1, parent = #blocked}>>
    %6 = tt.expand_dims %5 {axis = 1 : i32} : tensor<64xi32, #ttg.slice<{dim = 1, parent = #blocked}>> -> tensor<64x1xi32, #blocked>
    %7 = arith.muli %6, %cst : tensor<64x1xi32, #blocked>
    %8 = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 0, parent = #blocked}>>
    %9 = tt.expand_dims %8 {axis = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 0, parent = #blocked}>> -> tensor<1x64xi32, #blocked>
    %10 = tt.broadcast %7 : tensor<64x1xi32, #blocked> -> tensor<64x64xi32, #blocked>
    %11 = tt.broadcast %9 : tensor<1x64xi32, #blocked> -> tensor<64x64xi32, #blocked>
    %12 = arith.addi %10, %11 : tensor<64x64xi32, #blocked>
    %13 = tt.splat %arg2 : !tt.ptr<f32> -> tensor<64x64x!tt.ptr<f32>, #blocked>
    %14 = tt.addptr %13, %12 : tensor<64x64x!tt.ptr<f32>, #blocked>, tensor<64x64xi32, #blocked>
    %result_1 = ttng.tmem_load %result : !ttg.memdesc<64x64xf32, #tmem, #ttng.tensor_memory, mutable> -> tensor<64x64xf32, #linear>
    %15 = ttg.convert_layout %result_1 : tensor<64x64xf32, #linear> -> tensor<64x64xf32, #blocked>
    tt.store %14, %15 : tensor<64x64x!tt.ptr<f32>, #blocked>
    tt.return
  }
}
