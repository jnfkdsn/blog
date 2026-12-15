#blocked = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [2, 16], warpsPerCTA = [4, 1], order = [1, 0]}>
#linear = #ttg.linear<{register = [[0, 1], [0, 2], [0, 4], [0, 8], [0, 16]], lane = [[1, 0], [2, 0], [4, 0], [8, 0], [0, 32]], warp = [[16, 0], [32, 0]], block = []}>
#shared = #ttg.nvmma_shared<{swizzlingByteWidth = 64, transposed = false, elementBitWidth = 16}>
#shared1 = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16}>
#shared2 = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#smem = #ttg.shared_memory
#tmem = #ttng.tensor_memory_encoding<blockM = 64, blockN = 64, colStride = 1>
module attributes {ttg.maxnreg = 256 : i32, "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:100", "ttg.threads-per-warp" = 32 : i32, "ttg.total-num-warps" = 8 : i32} {
  tt.func public @gemm(%arg0: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %arg1: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %arg2: !tt.ptr<f32> {tt.divisibility = 16 : i32}) attributes {noinline = false} {
    %cst = arith.constant dense<64> : tensor<64x1xi32, #blocked>
    %c64_i32 = arith.constant 64 : i32
    %c256_i32 = arith.constant 256 : i32
    %c0_i32 = arith.constant 0 : i32
    %true = arith.constant true
    %cst_0 = arith.constant dense<0.000000e+00> : tensor<64x64xf32, #linear>
    %c1_i32 = arith.constant 1 : i32
    %c2_i32 = arith.constant 2 : i32
    %c32_i32 = arith.constant 32 : i32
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
    %4 = ttg.local_alloc : () -> !ttg.memdesc<1x1xi64, #shared2, #smem, mutable>
    %5 = ttg.memdesc_index %4[%c0_i32] : !ttg.memdesc<1x1xi64, #shared2, #smem, mutable> -> !ttg.memdesc<1xi64, #shared2, #smem, mutable>
    ttng.init_barrier %5, 1 : !ttg.memdesc<1xi64, #shared2, #smem, mutable>
    %6 = ttg.local_alloc : () -> !ttg.memdesc<1x1xi64, #shared2, #smem, mutable>
    %7 = ttg.memdesc_index %6[%c0_i32] : !ttg.memdesc<1x1xi64, #shared2, #smem, mutable> -> !ttg.memdesc<1xi64, #shared2, #smem, mutable>
    ttng.init_barrier %7, 1 : !ttg.memdesc<1xi64, #shared2, #smem, mutable>
    ttng.wait_barrier %5, %c1_i32 : !ttg.memdesc<1xi64, #shared2, #smem, mutable>
    %result = ttng.tmem_alloc : () -> !ttg.memdesc<1x64x64xf32, #tmem, #ttng.tensor_memory, mutable>
    %8 = ttg.memdesc_index %result[%c0_i32] : !ttg.memdesc<1x64x64xf32, #tmem, #ttng.tensor_memory, mutable> -> !ttg.memdesc<64x64xf32, #tmem, #ttng.tensor_memory, mutable>
    ttng.tmem_store %cst_0, %8, %true : tensor<64x64xf32, #linear> -> !ttg.memdesc<64x64xf32, #tmem, #ttng.tensor_memory, mutable>
    %9 = ttg.local_alloc : () -> !ttg.memdesc<3x64x32xf16, #shared, #smem, mutable>
    %10 = ttg.local_alloc : () -> !ttg.memdesc<3x32x64xf16, #shared1, #smem, mutable>
    %11 = ttg.local_alloc : () -> !ttg.memdesc<3x1xi64, #shared2, #smem, mutable>
    %12 = ttg.memdesc_index %11[%c0_i32] : !ttg.memdesc<3x1xi64, #shared2, #smem, mutable> -> !ttg.memdesc<1xi64, #shared2, #smem, mutable>
    ttng.init_barrier %12, 1 : !ttg.memdesc<1xi64, #shared2, #smem, mutable>
    %13 = ttg.memdesc_index %11[%c1_i32] : !ttg.memdesc<3x1xi64, #shared2, #smem, mutable> -> !ttg.memdesc<1xi64, #shared2, #smem, mutable>
    ttng.init_barrier %13, 1 : !ttg.memdesc<1xi64, #shared2, #smem, mutable>
    %14 = ttg.memdesc_index %11[%c2_i32] : !ttg.memdesc<3x1xi64, #shared2, #smem, mutable> -> !ttg.memdesc<1xi64, #shared2, #smem, mutable>
    ttng.init_barrier %14, 1 : !ttg.memdesc<1xi64, #shared2, #smem, mutable>
    %15 = ttg.local_alloc : () -> !ttg.memdesc<3x1xi64, #shared2, #smem, mutable>
    %16 = ttg.memdesc_index %15[%c0_i32] : !ttg.memdesc<3x1xi64, #shared2, #smem, mutable> -> !ttg.memdesc<1xi64, #shared2, #smem, mutable>
    ttng.init_barrier %16, 1 : !ttg.memdesc<1xi64, #shared2, #smem, mutable>
    %17 = ttg.memdesc_index %15[%c1_i32] : !ttg.memdesc<3x1xi64, #shared2, #smem, mutable> -> !ttg.memdesc<1xi64, #shared2, #smem, mutable>
    ttng.init_barrier %17, 1 : !ttg.memdesc<1xi64, #shared2, #smem, mutable>
    %18 = ttg.memdesc_index %15[%c2_i32] : !ttg.memdesc<3x1xi64, #shared2, #smem, mutable> -> !ttg.memdesc<1xi64, #shared2, #smem, mutable>
    ttng.init_barrier %18, 1 : !ttg.memdesc<1xi64, #shared2, #smem, mutable>
    ttg.warp_specialize(%15, %9, %10, %result, %11, %6, %1, %3) attributes {actualRegisters = array<i32: 488, 24, 24, 24>, requestedRegisters = array<i32: 24, 24, 16>, warpGroupStartIds = array<i32: 6, 4, 7>}
    default {
      ttg.warp_yield
    }
    partition0(%arg3: !ttg.memdesc<3x1xi64, #shared2, #smem, mutable>, %arg4: !ttg.memdesc<3x64x32xf16, #shared, #smem, mutable>, %arg5: !ttg.memdesc<3x32x64xf16, #shared1, #smem, mutable>, %arg6: !ttg.memdesc<1x64x64xf32, #tmem, #ttng.tensor_memory, mutable>, %arg7: !ttg.memdesc<3x1xi64, #shared2, #smem, mutable>, %arg8: !ttg.memdesc<1x1xi64, #shared2, #smem, mutable>, %arg9: !tt.tensordesc<64x32xf16, #shared>, %arg10: !tt.tensordesc<32x64xf16, #shared1>) num_warps(1) {
      %false = arith.constant false
      %c32_i32_2 = arith.constant 32 : i32
      %c256_i32_3 = arith.constant 256 : i32
      %c0_i32_4 = arith.constant 0 : i32
      %true_5 = arith.constant true
      %c1_i32_6 = arith.constant 1 : i32
      %c2_i32_7 = arith.constant 2 : i32
      %c3_i32 = arith.constant 3 : i32
      %30:3 = scf.for %arg11 = %c0_i32_4 to %c256_i32_3 step %c32_i32_2 iter_args(%arg12 = %false, %arg13 = %c2_i32_7, %arg14 = %c1_i32_6) -> (i1, i32, i32)  : i32 {
        %32 = arith.addi %arg13, %c1_i32_6 : i32
        %33 = arith.cmpi eq, %32, %c3_i32 : i32
        %34 = arith.select %33, %c0_i32_4, %32 : i32
        %35 = arith.xori %arg14, %c1_i32_6 : i32
        %36 = arith.select %33, %35, %arg14 : i32
        %37 = ttg.memdesc_index %arg3[%34] : !ttg.memdesc<3x1xi64, #shared2, #smem, mutable> -> !ttg.memdesc<1xi64, #shared2, #smem, mutable>
        ttng.wait_barrier %37, %36 : !ttg.memdesc<1xi64, #shared2, #smem, mutable>
        %38 = ttg.memdesc_index %arg4[%34] : !ttg.memdesc<3x64x32xf16, #shared, #smem, mutable> -> !ttg.memdesc<64x32xf16, #shared, #smem, mutable>
        %39 = ttg.memdesc_index %arg5[%34] : !ttg.memdesc<3x32x64xf16, #shared1, #smem, mutable> -> !ttg.memdesc<32x64xf16, #shared1, #smem, mutable>
        %40 = ttg.memdesc_index %arg6[%c0_i32_4] : !ttg.memdesc<1x64x64xf32, #tmem, #ttng.tensor_memory, mutable> -> !ttg.memdesc<64x64xf32, #tmem, #ttng.tensor_memory, mutable>
        %41 = ttg.memdesc_index %arg7[%34] : !ttg.memdesc<3x1xi64, #shared2, #smem, mutable> -> !ttg.memdesc<1xi64, #shared2, #smem, mutable>
        ttng.tc_gen5_mma %38, %39, %40, %arg12, %true_5, %41[%true_5] {is_async} : !ttg.memdesc<64x32xf16, #shared, #smem, mutable>, !ttg.memdesc<32x64xf16, #shared1, #smem, mutable>, !ttg.memdesc<64x64xf32, #tmem, #ttng.tensor_memory, mutable>, !ttg.memdesc<1xi64, #shared2, #smem, mutable>
        scf.yield %true_5, %34, %36 : i1, i32, i32
      } {tt.warp_specialize}
      %31 = ttg.memdesc_index %arg8[%c0_i32_4] : !ttg.memdesc<1x1xi64, #shared2, #smem, mutable> -> !ttg.memdesc<1xi64, #shared2, #smem, mutable>
      ttng.tc_gen5_commit %31 : !ttg.memdesc<1xi64, #shared2, #smem, mutable>
      ttg.warp_return
    }
    partition1(%arg3: !ttg.memdesc<3x1xi64, #shared2, #smem, mutable>, %arg4: !ttg.memdesc<3x64x32xf16, #shared, #smem, mutable>, %arg5: !ttg.memdesc<3x32x64xf16, #shared1, #smem, mutable>, %arg6: !ttg.memdesc<1x64x64xf32, #tmem, #ttng.tensor_memory, mutable>, %arg7: !ttg.memdesc<3x1xi64, #shared2, #smem, mutable>, %arg8: !ttg.memdesc<1x1xi64, #shared2, #smem, mutable>, %arg9: !tt.tensordesc<64x32xf16, #shared>, %arg10: !tt.tensordesc<32x64xf16, #shared1>) num_warps(2) {
      %c32_i32_2 = arith.constant 32 : i32
      %c256_i32_3 = arith.constant 256 : i32
      %c0_i32_4 = arith.constant 0 : i32
      %true_5 = arith.constant true
      %c1_i32_6 = arith.constant 1 : i32
      %c2_i32_7 = arith.constant 2 : i32
      %c3_i32 = arith.constant 3 : i32
      %30:2 = scf.for %arg11 = %c0_i32_4 to %c256_i32_3 step %c32_i32_2 iter_args(%arg12 = %c2_i32_7, %arg13 = %c0_i32_4) -> (i32, i32)  : i32 {
        %31 = arith.addi %arg12, %c1_i32_6 : i32
        %32 = arith.cmpi eq, %31, %c3_i32 : i32
        %33 = arith.select %32, %c0_i32_4, %31 : i32
        %34 = arith.xori %arg13, %c1_i32_6 : i32
        %35 = arith.select %32, %34, %arg13 : i32
        %36 = ttg.memdesc_index %arg7[%33] : !ttg.memdesc<3x1xi64, #shared2, #smem, mutable> -> !ttg.memdesc<1xi64, #shared2, #smem, mutable>
        ttng.wait_barrier %36, %35 : !ttg.memdesc<1xi64, #shared2, #smem, mutable>
        %37 = ttg.memdesc_index %arg4[%33] : !ttg.memdesc<3x64x32xf16, #shared, #smem, mutable> -> !ttg.memdesc<64x32xf16, #shared, #smem, mutable>
        %38 = ttg.memdesc_index %arg5[%33] : !ttg.memdesc<3x32x64xf16, #shared1, #smem, mutable> -> !ttg.memdesc<32x64xf16, #shared1, #smem, mutable>
        %39 = ttg.memdesc_index %arg3[%33] : !ttg.memdesc<3x1xi64, #shared2, #smem, mutable> -> !ttg.memdesc<1xi64, #shared2, #smem, mutable>
        ttng.barrier_expect %39, 8192, %true_5 : !ttg.memdesc<1xi64, #shared2, #smem, mutable>
        ttng.async_tma_copy_global_to_local %arg9[%c0_i32_4, %arg11] %37, %39, %true_5 : !tt.tensordesc<64x32xf16, #shared>, !ttg.memdesc<1xi64, #shared2, #smem, mutable> -> !ttg.memdesc<64x32xf16, #shared, #smem, mutable>
        ttng.async_tma_copy_global_to_local %arg10[%arg11, %c0_i32_4] %38, %39, %true_5 : !tt.tensordesc<32x64xf16, #shared1>, !ttg.memdesc<1xi64, #shared2, #smem, mutable> -> !ttg.memdesc<32x64xf16, #shared1, #smem, mutable>
        scf.yield %33, %35 : i32, i32
      } {tt.warp_specialize}
      ttg.warp_return
    }
    partition2(%arg3: !ttg.memdesc<3x1xi64, #shared2, #smem, mutable>, %arg4: !ttg.memdesc<3x64x32xf16, #shared, #smem, mutable>, %arg5: !ttg.memdesc<3x32x64xf16, #shared1, #smem, mutable>, %arg6: !ttg.memdesc<1x64x64xf32, #tmem, #ttng.tensor_memory, mutable>, %arg7: !ttg.memdesc<3x1xi64, #shared2, #smem, mutable>, %arg8: !ttg.memdesc<1x1xi64, #shared2, #smem, mutable>, %arg9: !tt.tensordesc<64x32xf16, #shared>, %arg10: !tt.tensordesc<32x64xf16, #shared1>) num_warps(1) {
      ttg.warp_return
    } : (!ttg.memdesc<3x1xi64, #shared2, #smem, mutable>, !ttg.memdesc<3x64x32xf16, #shared, #smem, mutable>, !ttg.memdesc<3x32x64xf16, #shared1, #smem, mutable>, !ttg.memdesc<1x64x64xf32, #tmem, #ttng.tensor_memory, mutable>, !ttg.memdesc<3x1xi64, #shared2, #smem, mutable>, !ttg.memdesc<1x1xi64, #shared2, #smem, mutable>, !tt.tensordesc<64x32xf16, #shared>, !tt.tensordesc<32x64xf16, #shared1>) -> ()
    ttng.inval_barrier %12 : !ttg.memdesc<1xi64, #shared2, #smem, mutable>
    ttng.inval_barrier %13 : !ttg.memdesc<1xi64, #shared2, #smem, mutable>
    ttng.inval_barrier %14 : !ttg.memdesc<1xi64, #shared2, #smem, mutable>
    ttg.local_dealloc %11 : !ttg.memdesc<3x1xi64, #shared2, #smem, mutable>
    ttng.inval_barrier %16 : !ttg.memdesc<1xi64, #shared2, #smem, mutable>
    ttng.inval_barrier %17 : !ttg.memdesc<1xi64, #shared2, #smem, mutable>
    ttng.inval_barrier %18 : !ttg.memdesc<1xi64, #shared2, #smem, mutable>
    ttg.local_dealloc %15 : !ttg.memdesc<3x1xi64, #shared2, #smem, mutable>
    ttng.wait_barrier %7, %c0_i32 : !ttg.memdesc<1xi64, #shared2, #smem, mutable>
    %result_1 = ttng.tmem_load %8 : !ttg.memdesc<64x64xf32, #tmem, #ttng.tensor_memory, mutable> -> tensor<64x64xf32, #linear>
    ttng.arrive_barrier %5, 1 : !ttg.memdesc<1xi64, #shared2, #smem, mutable>
    ttng.inval_barrier %5 : !ttg.memdesc<1xi64, #shared2, #smem, mutable>
    ttg.local_dealloc %4 : !ttg.memdesc<1x1xi64, #shared2, #smem, mutable>
    ttng.inval_barrier %7 : !ttg.memdesc<1xi64, #shared2, #smem, mutable>
    ttg.local_dealloc %6 : !ttg.memdesc<1x1xi64, #shared2, #smem, mutable>
    %19 = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 1, parent = #blocked}>>
    %20 = tt.expand_dims %19 {axis = 1 : i32} : tensor<64xi32, #ttg.slice<{dim = 1, parent = #blocked}>> -> tensor<64x1xi32, #blocked>
    %21 = arith.muli %20, %cst : tensor<64x1xi32, #blocked>
    %22 = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 0, parent = #blocked}>>
    %23 = tt.expand_dims %22 {axis = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 0, parent = #blocked}>> -> tensor<1x64xi32, #blocked>
    %24 = tt.broadcast %21 : tensor<64x1xi32, #blocked> -> tensor<64x64xi32, #blocked>
    %25 = tt.broadcast %23 : tensor<1x64xi32, #blocked> -> tensor<64x64xi32, #blocked>
    %26 = arith.addi %24, %25 : tensor<64x64xi32, #blocked>
    %27 = tt.splat %arg2 : !tt.ptr<f32> -> tensor<64x64x!tt.ptr<f32>, #blocked>
    %28 = tt.addptr %27, %26 : tensor<64x64x!tt.ptr<f32>, #blocked>, tensor<64x64xi32, #blocked>
    %29 = ttg.convert_layout %result_1 : tensor<64x64xf32, #linear> -> tensor<64x64xf32, #blocked>
    tt.store %28, %29 : tensor<64x64x!tt.ptr<f32>, #blocked>
    tt.return
  }
}

