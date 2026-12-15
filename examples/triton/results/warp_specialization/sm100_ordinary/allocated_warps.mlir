#blocked = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [2, 16], warpsPerCTA = [4, 1], order = [1, 0]}>
#linear = #ttg.linear<{register = [[0, 1], [0, 2], [0, 4], [0, 8], [0, 16]], lane = [[1, 0], [2, 0], [4, 0], [8, 0], [0, 32]], warp = [[16, 0], [32, 0]], block = []}>
#shared = #ttg.nvmma_shared<{swizzlingByteWidth = 64, transposed = false, elementBitWidth = 16}>
#shared1 = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16}>
#shared2 = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#smem = #ttg.shared_memory
#tmem = #ttng.tensor_memory_encoding<blockM = 64, blockN = 64, colStride = 1>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:100", "ttg.threads-per-warp" = 32 : i32, "ttg.total-num-warps" = 4 : i32} {
  tt.func public @gemm(%arg0: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %arg1: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %arg2: !tt.ptr<f32> {tt.divisibility = 16 : i32}) attributes {noinline = false} {
    %false = arith.constant false
    %cst = arith.constant dense<64> : tensor<64x1xi32, #blocked>
    %c32_i32 = arith.constant 32 : i32
    %c64_i32 = arith.constant 64 : i32
    %c256_i32 = arith.constant 256 : i32
    %c0_i32 = arith.constant 0 : i32
    %true = arith.constant true
    %cst_0 = arith.constant dense<0.000000e+00> : tensor<64x64xf32, #linear>
    %c1_i32 = arith.constant 1 : i32
    %c2_i32 = arith.constant 2 : i32
    %c3_i32 = arith.constant 3 : i32
    %c224_i32 = arith.constant 224 : i32
    %c160_i32 = arith.constant 160 : i32
    %c96_i32 = arith.constant 96 : i32
    %c512_i64 = arith.constant 512 : i64
    %c128_i64 = arith.constant 128 : i64
    %0 = ttg.global_scratch_alloc {alignment = 128 : i32, nbytes = 128 : i32} : !tt.ptr<i8>
    ttng.tensormap_create %0, %arg0, [%c32_i32, %c64_i32], [%c256_i32, %c64_i32], [%c512_i64], [%c1_i32, %c1_i32] {elem_type = 6 : i32, fill_mode = 0 : i32, interleave_layout = 0 : i32, swizzle_mode = 2 : i32} : (!tt.ptr<i8>, !tt.ptr<f16>, i32, i32, i32, i32, i64, i32, i32) -> ()
    ttng.tensormap_fenceproxy_acquire %0 : !tt.ptr<i8>
    %1 = ttng.reinterpret_tensor_descriptor %0 : !tt.ptr<i8> to !tt.tensordesc<64x32xf16, #shared>
    %2 = ttg.global_scratch_alloc {alignment = 128 : i32, nbytes = 128 : i32} : !tt.ptr<i8>
    ttng.tensormap_create %2, %arg1, [%c64_i32, %c32_i32], [%c64_i32, %c256_i32], [%c128_i64], [%c1_i32, %c1_i32] {elem_type = 6 : i32, fill_mode = 0 : i32, interleave_layout = 0 : i32, swizzle_mode = 3 : i32} : (!tt.ptr<i8>, !tt.ptr<f16>, i32, i32, i32, i32, i64, i32, i32) -> ()
    ttng.tensormap_fenceproxy_acquire %2 : !tt.ptr<i8>
    %3 = ttng.reinterpret_tensor_descriptor %2 : !tt.ptr<i8> to !tt.tensordesc<32x64xf16, #shared1>
    %result = ttng.tmem_alloc : () -> !ttg.memdesc<64x64xf32, #tmem, #ttng.tensor_memory, mutable>
    ttng.tmem_store %cst_0, %result, %true : tensor<64x64xf32, #linear> -> !ttg.memdesc<64x64xf32, #tmem, #ttng.tensor_memory, mutable>
    %4 = ttg.local_alloc : () -> !ttg.memdesc<2x1xi64, #shared2, #smem, mutable>
    %5 = ttg.memdesc_index %4[%c0_i32] : !ttg.memdesc<2x1xi64, #shared2, #smem, mutable> -> !ttg.memdesc<1xi64, #shared2, #smem, mutable>
    ttng.init_barrier %5, 1 : !ttg.memdesc<1xi64, #shared2, #smem, mutable>
    %6 = ttg.memdesc_index %4[%c1_i32] : !ttg.memdesc<2x1xi64, #shared2, #smem, mutable> -> !ttg.memdesc<1xi64, #shared2, #smem, mutable>
    ttng.init_barrier %6, 1 : !ttg.memdesc<1xi64, #shared2, #smem, mutable>
    %7 = ttg.local_alloc : () -> !ttg.memdesc<3x64x32xf16, #shared, #smem, mutable>
    %8 = ttg.local_alloc : () -> !ttg.memdesc<3x32x64xf16, #shared1, #smem, mutable>
    %9 = ttg.local_alloc : () -> !ttg.memdesc<3x1xi64, #shared2, #smem, mutable>
    %10 = ttg.memdesc_index %9[%c0_i32] : !ttg.memdesc<3x1xi64, #shared2, #smem, mutable> -> !ttg.memdesc<1xi64, #shared2, #smem, mutable>
    ttng.init_barrier %10, 1 : !ttg.memdesc<1xi64, #shared2, #smem, mutable>
    %11 = ttg.memdesc_index %9[%c1_i32] : !ttg.memdesc<3x1xi64, #shared2, #smem, mutable> -> !ttg.memdesc<1xi64, #shared2, #smem, mutable>
    ttng.init_barrier %11, 1 : !ttg.memdesc<1xi64, #shared2, #smem, mutable>
    %12 = ttg.memdesc_index %9[%c2_i32] : !ttg.memdesc<3x1xi64, #shared2, #smem, mutable> -> !ttg.memdesc<1xi64, #shared2, #smem, mutable>
    ttng.init_barrier %12, 1 : !ttg.memdesc<1xi64, #shared2, #smem, mutable>
    ttng.barrier_expect %10, 8192, %true : !ttg.memdesc<1xi64, #shared2, #smem, mutable>
    %13 = ttg.memdesc_index %7[%c0_i32] : !ttg.memdesc<3x64x32xf16, #shared, #smem, mutable> -> !ttg.memdesc<64x32xf16, #shared, #smem, mutable>
    ttng.async_tma_copy_global_to_local %1[%c0_i32, %c0_i32] %13, %10, %true : !tt.tensordesc<64x32xf16, #shared>, !ttg.memdesc<1xi64, #shared2, #smem, mutable> -> !ttg.memdesc<64x32xf16, #shared, #smem, mutable>
    %14 = ttg.memdesc_index %8[%c0_i32] : !ttg.memdesc<3x32x64xf16, #shared1, #smem, mutable> -> !ttg.memdesc<32x64xf16, #shared1, #smem, mutable>
    ttng.async_tma_copy_global_to_local %3[%c0_i32, %c0_i32] %14, %10, %true : !tt.tensordesc<32x64xf16, #shared1>, !ttg.memdesc<1xi64, #shared2, #smem, mutable> -> !ttg.memdesc<32x64xf16, #shared1, #smem, mutable>
    ttng.barrier_expect %11, 8192, %true : !ttg.memdesc<1xi64, #shared2, #smem, mutable>
    %15 = ttg.memdesc_index %7[%c1_i32] : !ttg.memdesc<3x64x32xf16, #shared, #smem, mutable> -> !ttg.memdesc<64x32xf16, #shared, #smem, mutable>
    ttng.async_tma_copy_global_to_local %1[%c0_i32, %c32_i32] %15, %11, %true : !tt.tensordesc<64x32xf16, #shared>, !ttg.memdesc<1xi64, #shared2, #smem, mutable> -> !ttg.memdesc<64x32xf16, #shared, #smem, mutable>
    %16 = ttg.memdesc_index %8[%c1_i32] : !ttg.memdesc<3x32x64xf16, #shared1, #smem, mutable> -> !ttg.memdesc<32x64xf16, #shared1, #smem, mutable>
    ttng.async_tma_copy_global_to_local %3[%c32_i32, %c0_i32] %16, %11, %true : !tt.tensordesc<32x64xf16, #shared1>, !ttg.memdesc<1xi64, #shared2, #smem, mutable> -> !ttg.memdesc<32x64xf16, #shared1, #smem, mutable>
    ttng.wait_barrier %10, %c0_i32, %true : !ttg.memdesc<1xi64, #shared2, #smem, mutable>
    ttng.tc_gen5_mma %13, %14, %result, %false, %true, %5[%true] {is_async} : !ttg.memdesc<64x32xf16, #shared, #smem, mutable>, !ttg.memdesc<32x64xf16, #shared1, #smem, mutable>, !ttg.memdesc<64x64xf32, #tmem, #ttng.tensor_memory, mutable>, !ttg.memdesc<1xi64, #shared2, #smem, mutable>
    ttng.barrier_expect %12, 8192, %true : !ttg.memdesc<1xi64, #shared2, #smem, mutable>
    %17 = ttg.memdesc_index %7[%c2_i32] : !ttg.memdesc<3x64x32xf16, #shared, #smem, mutable> -> !ttg.memdesc<64x32xf16, #shared, #smem, mutable>
    ttng.async_tma_copy_global_to_local %1[%c0_i32, %c64_i32] %17, %12, %true : !tt.tensordesc<64x32xf16, #shared>, !ttg.memdesc<1xi64, #shared2, #smem, mutable> -> !ttg.memdesc<64x32xf16, #shared, #smem, mutable>
    %18 = ttg.memdesc_index %8[%c2_i32] : !ttg.memdesc<3x32x64xf16, #shared1, #smem, mutable> -> !ttg.memdesc<32x64xf16, #shared1, #smem, mutable>
    ttng.async_tma_copy_global_to_local %3[%c64_i32, %c0_i32] %18, %12, %true : !tt.tensordesc<32x64xf16, #shared1>, !ttg.memdesc<1xi64, #shared2, #smem, mutable> -> !ttg.memdesc<32x64xf16, #shared1, #smem, mutable>
    %19:9 = scf.for %arg3 = %c0_i32 to %c224_i32 step %c32_i32 iter_args(%arg4 = %c0_i32, %arg5 = %c1_i32, %arg6 = %c2_i32, %arg7 = %c0_i32, %arg8 = %c0_i32, %arg9 = %5, %arg10 = %c0_i32, %arg11 = %13, %arg12 = %14) -> (i32, i32, i32, i32, i32, !ttg.memdesc<1xi64, #shared2, #smem, mutable>, i32, !ttg.memdesc<64x32xf16, #shared, #smem, mutable>, !ttg.memdesc<32x64xf16, #shared1, #smem, mutable>)  : i32 {
      %31 = arith.cmpi slt, %arg3, %c160_i32 : i32
      %32 = arith.addi %arg7, %c1_i32 : i32
      %33 = arith.cmpi sge, %32, %c3_i32 : i32
      %34 = arith.select %33, %c0_i32, %32 : i32
      %35 = arith.xori %arg8, %c1_i32 : i32
      %36 = arith.select %33, %35, %arg8 : i32
      %37 = ttg.memdesc_index %9[%34] : !ttg.memdesc<3x1xi64, #shared2, #smem, mutable> -> !ttg.memdesc<1xi64, #shared2, #smem, mutable>
      ttng.wait_barrier %37, %36, %true : !ttg.memdesc<1xi64, #shared2, #smem, mutable>
      %38 = ttg.memdesc_index %8[%34] : !ttg.memdesc<3x32x64xf16, #shared1, #smem, mutable> -> !ttg.memdesc<32x64xf16, #shared1, #smem, mutable>
      %39 = ttg.memdesc_index %7[%34] : !ttg.memdesc<3x64x32xf16, #shared, #smem, mutable> -> !ttg.memdesc<64x32xf16, #shared, #smem, mutable>
      %40 = ttg.memdesc_index %4[%arg5] : !ttg.memdesc<2x1xi64, #shared2, #smem, mutable> -> !ttg.memdesc<1xi64, #shared2, #smem, mutable>
      ttng.tc_gen5_mma %39, %38, %result, %true, %true, %40[%true] {is_async} : !ttg.memdesc<64x32xf16, #shared, #smem, mutable>, !ttg.memdesc<32x64xf16, #shared1, #smem, mutable>, !ttg.memdesc<64x64xf32, #tmem, #ttng.tensor_memory, mutable>, !ttg.memdesc<1xi64, #shared2, #smem, mutable>
      ttng.wait_barrier %arg9, %arg10 deps %arg11, %arg12 : !ttg.memdesc<1xi64, #shared2, #smem, mutable>, !ttg.memdesc<64x32xf16, #shared, #smem, mutable>, !ttg.memdesc<32x64xf16, #shared1, #smem, mutable>
      %41 = arith.xori %arg4, %c1_i32 : i32
      %42 = arith.addi %arg5, %c1_i32 : i32
      %43 = arith.cmpi sge, %42, %c2_i32 : i32
      %44 = arith.select %43, %c0_i32, %42 : i32
      %45 = arith.select %43, %41, %arg4 : i32
      %46 = arith.addi %arg6, %c1_i32 : i32
      %47 = arith.cmpi sge, %46, %c3_i32 : i32
      %48 = arith.select %47, %c0_i32, %46 : i32
      %49 = ttg.memdesc_index %9[%48] : !ttg.memdesc<3x1xi64, #shared2, #smem, mutable> -> !ttg.memdesc<1xi64, #shared2, #smem, mutable>
      ttng.barrier_expect %49, 8192, %31 : !ttg.memdesc<1xi64, #shared2, #smem, mutable>
      %50 = ttg.memdesc_index %7[%48] : !ttg.memdesc<3x64x32xf16, #shared, #smem, mutable> -> !ttg.memdesc<64x32xf16, #shared, #smem, mutable>
      %51 = arith.addi %arg3, %c96_i32 : i32
      ttng.async_tma_copy_global_to_local %1[%c0_i32, %51] %50, %49, %31 : !tt.tensordesc<64x32xf16, #shared>, !ttg.memdesc<1xi64, #shared2, #smem, mutable> -> !ttg.memdesc<64x32xf16, #shared, #smem, mutable>
      %52 = ttg.memdesc_index %8[%48] : !ttg.memdesc<3x32x64xf16, #shared1, #smem, mutable> -> !ttg.memdesc<32x64xf16, #shared1, #smem, mutable>
      ttng.async_tma_copy_global_to_local %3[%51, %c0_i32] %52, %49, %31 : !tt.tensordesc<32x64xf16, #shared1>, !ttg.memdesc<1xi64, #shared2, #smem, mutable> -> !ttg.memdesc<32x64xf16, #shared1, #smem, mutable>
      scf.yield %45, %44, %48, %34, %36, %40, %arg4, %39, %38 : i32, i32, i32, i32, i32, !ttg.memdesc<1xi64, #shared2, #smem, mutable>, i32, !ttg.memdesc<64x32xf16, #shared, #smem, mutable>, !ttg.memdesc<32x64xf16, #shared1, #smem, mutable>
    }
    ttng.wait_barrier %19#5, %19#6 deps %19#7, %19#8 : !ttg.memdesc<1xi64, #shared2, #smem, mutable>, !ttg.memdesc<64x32xf16, #shared, #smem, mutable>, !ttg.memdesc<32x64xf16, #shared1, #smem, mutable>
    ttng.inval_barrier %10 : !ttg.memdesc<1xi64, #shared2, #smem, mutable>
    ttng.inval_barrier %11 : !ttg.memdesc<1xi64, #shared2, #smem, mutable>
    ttng.inval_barrier %12 : !ttg.memdesc<1xi64, #shared2, #smem, mutable>
    ttg.local_dealloc %9 : !ttg.memdesc<3x1xi64, #shared2, #smem, mutable>
    ttg.local_dealloc %8 : !ttg.memdesc<3x32x64xf16, #shared1, #smem, mutable>
    ttg.local_dealloc %7 : !ttg.memdesc<3x64x32xf16, #shared, #smem, mutable>
    ttng.inval_barrier %5 : !ttg.memdesc<1xi64, #shared2, #smem, mutable>
    ttng.inval_barrier %6 : !ttg.memdesc<1xi64, #shared2, #smem, mutable>
    ttg.local_dealloc %4 : !ttg.memdesc<2x1xi64, #shared2, #smem, mutable>
    %20 = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 1, parent = #blocked}>>
    %21 = tt.expand_dims %20 {axis = 1 : i32} : tensor<64xi32, #ttg.slice<{dim = 1, parent = #blocked}>> -> tensor<64x1xi32, #blocked>
    %22 = arith.muli %21, %cst : tensor<64x1xi32, #blocked>
    %23 = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 0, parent = #blocked}>>
    %24 = tt.expand_dims %23 {axis = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 0, parent = #blocked}>> -> tensor<1x64xi32, #blocked>
    %25 = tt.broadcast %22 : tensor<64x1xi32, #blocked> -> tensor<64x64xi32, #blocked>
    %26 = tt.broadcast %24 : tensor<1x64xi32, #blocked> -> tensor<64x64xi32, #blocked>
    %27 = arith.addi %25, %26 : tensor<64x64xi32, #blocked>
    %28 = tt.splat %arg2 : !tt.ptr<f32> -> tensor<64x64x!tt.ptr<f32>, #blocked>
    %29 = tt.addptr %28, %27 : tensor<64x64x!tt.ptr<f32>, #blocked>, tensor<64x64xi32, #blocked>
    %result_1 = ttng.tmem_load %result : !ttg.memdesc<64x64xf32, #tmem, #ttng.tensor_memory, mutable> -> tensor<64x64xf32, #linear>
    %30 = ttg.convert_layout %result_1 : tensor<64x64xf32, #linear> -> tensor<64x64xf32, #blocked>
    tt.store %29, %30 : tensor<64x64x!tt.ptr<f32>, #blocked>
    tt.return
  }
}

