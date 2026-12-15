#blocked = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [2, 16], warpsPerCTA = [4, 1], order = [1, 0]}>
#linear = #ttg.linear<{register = [[0, 1], [0, 2], [0, 4], [0, 8], [0, 16]], lane = [[1, 0], [2, 0], [4, 0], [8, 0], [0, 32]], warp = [[16, 0], [32, 0]], block = []}>
#shared = #ttg.nvmma_shared<{swizzlingByteWidth = 64, transposed = false, elementBitWidth = 16}>
#shared1 = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16}>
#shared2 = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#smem = #ttg.shared_memory
#tmem = #ttng.tensor_memory_encoding<blockM = 64, blockN = 64, colStride = 1>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:100", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @gemm(%arg0: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %arg1: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %arg2: !tt.ptr<f32> {tt.divisibility = 16 : i32}) attributes {noinline = false} {
    %c2_i32 = arith.constant 2 : i32
    %c1_i32 = arith.constant 1 : i32
    %cst = arith.constant dense<0.000000e+00> : tensor<64x64xf32, #linear>
    %true = arith.constant true
    %c0_i32 = arith.constant 0 : i32
    %c1_i64 = arith.constant 1 : i64
    %c256_i64 = arith.constant 256 : i64
    %c256_i32 = arith.constant 256 : i32
    %c64_i32 = arith.constant 64 : i32
    %c64_i64 = arith.constant 64 : i64
    %cst_0 = arith.constant dense<64> : tensor<64x1xi32, #blocked>
    %0 = tt.make_tensor_descriptor %arg0, [%c64_i32, %c256_i32], [%c256_i64, %c1_i64] : <f16>, <64x32xf16, #shared>
    %1 = tt.make_tensor_descriptor %arg1, [%c256_i32, %c64_i32], [%c64_i64, %c1_i64] : <f16>, <32x64xf16, #shared1>
    %result = ttng.tmem_alloc : () -> !ttg.memdesc<1x64x64xf32, #tmem, #ttng.tensor_memory, mutable>
    %2 = ttg.local_alloc : () -> !ttg.memdesc<1x1xi64, #shared2, #smem, mutable>
    %3 = ttg.memdesc_index %2[%c0_i32] : !ttg.memdesc<1x1xi64, #shared2, #smem, mutable> -> !ttg.memdesc<1xi64, #shared2, #smem, mutable>
    ttng.init_barrier %3, 1 : !ttg.memdesc<1xi64, #shared2, #smem, mutable>
    %4 = ttg.local_alloc : () -> !ttg.memdesc<1x1xi64, #shared2, #smem, mutable>
    %5 = ttg.memdesc_index %4[%c0_i32] : !ttg.memdesc<1x1xi64, #shared2, #smem, mutable> -> !ttg.memdesc<1xi64, #shared2, #smem, mutable>
    ttng.init_barrier %5, 1 : !ttg.memdesc<1xi64, #shared2, #smem, mutable>
    %6 = ttg.memdesc_index %2[%c0_i32] : !ttg.memdesc<1x1xi64, #shared2, #smem, mutable> -> !ttg.memdesc<1xi64, #shared2, #smem, mutable>
    ttng.wait_barrier %6, %c1_i32 : !ttg.memdesc<1xi64, #shared2, #smem, mutable>
    %7 = ttg.memdesc_index %result[%c0_i32] : !ttg.memdesc<1x64x64xf32, #tmem, #ttng.tensor_memory, mutable> -> !ttg.memdesc<64x64xf32, #tmem, #ttng.tensor_memory, mutable>
    %8 = ttng.tmem_store %cst, %7[], %true : tensor<64x64xf32, #linear> -> !ttg.memdesc<64x64xf32, #tmem, #ttng.tensor_memory, mutable>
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
    ttg.warp_specialize(%15, %9, %10, %result, %11, %c0_i32, %c1_i32, %4, %0, %1)
    default {
      ttg.warp_yield
    }
    partition0(%arg3: !ttg.memdesc<3x1xi64, #shared2, #smem, mutable>, %arg4: !ttg.memdesc<3x64x32xf16, #shared, #smem, mutable>, %arg5: !ttg.memdesc<3x32x64xf16, #shared1, #smem, mutable>, %arg6: !ttg.memdesc<1x64x64xf32, #tmem, #ttng.tensor_memory, mutable>, %arg7: !ttg.memdesc<3x1xi64, #shared2, #smem, mutable>, %arg8: i32, %arg9: i32, %arg10: !ttg.memdesc<1x1xi64, #shared2, #smem, mutable>, %arg11: !tt.tensordesc<64x32xf16, #shared>, %arg12: !tt.tensordesc<32x64xf16, #shared1>) num_warps(4) {
      %c3_i32 = arith.constant {loop.cluster = 0 : i32, loop.stage = 2 : i32} 3 : i32
      %c2_i32_2 = arith.constant 2 : i32
      %c1_i32_3 = arith.constant 1 : i32
      %41 = ub.poison : !ttg.async.token
      %true_4 = arith.constant true
      %c0_i32_5 = arith.constant 0 : i32
      %c256_i32_6 = arith.constant 256 : i32
      %c32_i32 = arith.constant 32 : i32
      %false = arith.constant false
      %42:6 = scf.for %arg13 = %c0_i32_5 to %c256_i32_6 step %c32_i32 iter_args(%arg14 = %false, %arg15 = %41, %arg16 = %arg8, %arg17 = %arg9, %arg18 = %c2_i32_2, %arg19 = %c1_i32_3) -> (i1, !ttg.async.token, i32, i32, i32, i32)  : i32 {
        %44 = arith.addi %arg18, %c1_i32_3 {loop.cluster = 0 : i32, loop.stage = 2 : i32} : i32
        %45 = arith.cmpi eq, %44, %c3_i32 {loop.cluster = 0 : i32, loop.stage = 2 : i32} : i32
        %46 = arith.select %45, %c0_i32_5, %44 {loop.cluster = 0 : i32, loop.stage = 2 : i32} : i32
        %47 = arith.xori %arg19, %c1_i32_3 {loop.cluster = 0 : i32, loop.stage = 2 : i32} : i32
        %48 = arith.select %45, %47, %arg19 {loop.cluster = 0 : i32, loop.stage = 2 : i32} : i32
        %49 = ttg.memdesc_index %arg3[%46] {loop.cluster = 0 : i32, loop.stage = 2 : i32} : !ttg.memdesc<3x1xi64, #shared2, #smem, mutable> -> !ttg.memdesc<1xi64, #shared2, #smem, mutable>
        ttng.wait_barrier %49, %48 {loop.cluster = 0 : i32, loop.stage = 2 : i32} : !ttg.memdesc<1xi64, #shared2, #smem, mutable>
        %50 = ttg.memdesc_index %arg4[%46] {loop.cluster = 0 : i32, loop.stage = 2 : i32} : !ttg.memdesc<3x64x32xf16, #shared, #smem, mutable> -> !ttg.memdesc<64x32xf16, #shared, #smem, mutable>
        %51 = ttg.memdesc_index %arg5[%46] {loop.cluster = 0 : i32, loop.stage = 2 : i32} : !ttg.memdesc<3x32x64xf16, #shared1, #smem, mutable> -> !ttg.memdesc<32x64xf16, #shared1, #smem, mutable>
        %52 = ttg.memdesc_index %arg6[%arg16] {loop.cluster = 0 : i32, loop.stage = 2 : i32} : !ttg.memdesc<1x64x64xf32, #tmem, #ttng.tensor_memory, mutable> -> !ttg.memdesc<64x64xf32, #tmem, #ttng.tensor_memory, mutable>
        %53 = ttng.tc_gen5_mma %50, %51, %52[], %arg14, %true_4 {is_async, loop.cluster = 0 : i32, loop.stage = 2 : i32, tt.self_latency = 0 : i32} : !ttg.memdesc<64x32xf16, #shared, #smem, mutable>, !ttg.memdesc<32x64xf16, #shared1, #smem, mutable>, !ttg.memdesc<64x64xf32, #tmem, #ttng.tensor_memory, mutable>
        %54 = ttg.memdesc_index %arg7[%46] {loop.cluster = 0 : i32, loop.stage = 2 : i32} : !ttg.memdesc<3x1xi64, #shared2, #smem, mutable> -> !ttg.memdesc<1xi64, #shared2, #smem, mutable>
        ttng.tc_gen5_commit %54 {loop.cluster = 0 : i32, loop.stage = 2 : i32} : !ttg.memdesc<1xi64, #shared2, #smem, mutable>
        scf.yield %true_4, %arg15, %arg16, %arg17, %46, %48 : i1, !ttg.async.token, i32, i32, i32, i32
      } {tt.scheduled_max_stage = 2 : i32, tt.warp_specialize, ttg.warp_specialize.tag = 0 : i32}
      %43 = ttg.memdesc_index %arg10[%42#2] {ttg.partition = array<i32: 1>, ttg.warp_specialize.tag = 0 : i32} : !ttg.memdesc<1x1xi64, #shared2, #smem, mutable> -> !ttg.memdesc<1xi64, #shared2, #smem, mutable>
      ttng.tc_gen5_commit %43 {ttg.partition = array<i32: 1>, ttg.warp_specialize.tag = 0 : i32} : !ttg.memdesc<1xi64, #shared2, #smem, mutable>
      ttg.warp_return
    }
    partition1(%arg3: !ttg.memdesc<3x1xi64, #shared2, #smem, mutable>, %arg4: !ttg.memdesc<3x64x32xf16, #shared, #smem, mutable>, %arg5: !ttg.memdesc<3x32x64xf16, #shared1, #smem, mutable>, %arg6: !ttg.memdesc<1x64x64xf32, #tmem, #ttng.tensor_memory, mutable>, %arg7: !ttg.memdesc<3x1xi64, #shared2, #smem, mutable>, %arg8: i32, %arg9: i32, %arg10: !ttg.memdesc<1x1xi64, #shared2, #smem, mutable>, %arg11: !tt.tensordesc<64x32xf16, #shared>, %arg12: !tt.tensordesc<32x64xf16, #shared1>) num_warps(4) {
      %c3_i32 = arith.constant {loop.cluster = 0 : i32, loop.stage = 2 : i32} 3 : i32
      %c2_i32_2 = arith.constant 2 : i32
      %c1_i32_3 = arith.constant 1 : i32
      %true_4 = arith.constant true
      %c0_i32_5 = arith.constant 0 : i32
      %c256_i32_6 = arith.constant 256 : i32
      %c32_i32 = arith.constant 32 : i32
      %41:2 = scf.for %arg13 = %c0_i32_5 to %c256_i32_6 step %c32_i32 iter_args(%arg14 = %c2_i32_2, %arg15 = %c0_i32_5) -> (i32, i32)  : i32 {
        %42 = arith.addi %arg14, %c1_i32_3 {loop.cluster = 0 : i32, loop.stage = 0 : i32} : i32
        %43 = arith.cmpi eq, %42, %c3_i32 {loop.cluster = 0 : i32, loop.stage = 0 : i32} : i32
        %44 = arith.select %43, %c0_i32_5, %42 {loop.cluster = 0 : i32, loop.stage = 0 : i32} : i32
        %45 = arith.xori %arg15, %c1_i32_3 {loop.cluster = 0 : i32, loop.stage = 0 : i32} : i32
        %46 = arith.select %43, %45, %arg15 {loop.cluster = 0 : i32, loop.stage = 0 : i32} : i32
        %47 = ttg.memdesc_index %arg7[%44] {loop.cluster = 0 : i32, loop.stage = 0 : i32} : !ttg.memdesc<3x1xi64, #shared2, #smem, mutable> -> !ttg.memdesc<1xi64, #shared2, #smem, mutable>
        ttng.wait_barrier %47, %46 {loop.cluster = 0 : i32, loop.stage = 0 : i32} : !ttg.memdesc<1xi64, #shared2, #smem, mutable>
        %48 = ttg.memdesc_index %arg4[%44] {loop.cluster = 0 : i32, loop.stage = 0 : i32} : !ttg.memdesc<3x64x32xf16, #shared, #smem, mutable> -> !ttg.memdesc<64x32xf16, #shared, #smem, mutable>
        %49 = ttg.memdesc_index %arg5[%44] {loop.cluster = 0 : i32, loop.stage = 0 : i32} : !ttg.memdesc<3x32x64xf16, #shared1, #smem, mutable> -> !ttg.memdesc<32x64xf16, #shared1, #smem, mutable>
        %50 = ttg.memdesc_index %arg3[%44] {loop.cluster = 0 : i32, loop.stage = 0 : i32} : !ttg.memdesc<3x1xi64, #shared2, #smem, mutable> -> !ttg.memdesc<1xi64, #shared2, #smem, mutable>
        ttng.barrier_expect %50, 8192 {loop.cluster = 0 : i32, loop.stage = 0 : i32}, %true_4 : !ttg.memdesc<1xi64, #shared2, #smem, mutable>
        ttng.async_tma_copy_global_to_local %arg11[%c0_i32_5, %arg13] %48, %50, %true_4 {loop.cluster = 0 : i32, loop.stage = 0 : i32} : !tt.tensordesc<64x32xf16, #shared>, !ttg.memdesc<1xi64, #shared2, #smem, mutable> -> !ttg.memdesc<64x32xf16, #shared, #smem, mutable>
        ttng.async_tma_copy_global_to_local %arg12[%arg13, %c0_i32_5] %49, %50, %true_4 {loop.cluster = 0 : i32, loop.stage = 0 : i32} : !tt.tensordesc<32x64xf16, #shared1>, !ttg.memdesc<1xi64, #shared2, #smem, mutable> -> !ttg.memdesc<32x64xf16, #shared1, #smem, mutable>
        scf.yield %44, %46 : i32, i32
      } {tt.scheduled_max_stage = 2 : i32, tt.warp_specialize, ttg.warp_specialize.tag = 0 : i32}
      ttg.warp_return
    } : (!ttg.memdesc<3x1xi64, #shared2, #smem, mutable>, !ttg.memdesc<3x64x32xf16, #shared, #smem, mutable>, !ttg.memdesc<3x32x64xf16, #shared1, #smem, mutable>, !ttg.memdesc<1x64x64xf32, #tmem, #ttng.tensor_memory, mutable>, !ttg.memdesc<3x1xi64, #shared2, #smem, mutable>, i32, i32, !ttg.memdesc<1x1xi64, #shared2, #smem, mutable>, !tt.tensordesc<64x32xf16, #shared>, !tt.tensordesc<32x64xf16, #shared1>) -> ()
    %19 = ttg.memdesc_index %11[%c0_i32] : !ttg.memdesc<3x1xi64, #shared2, #smem, mutable> -> !ttg.memdesc<1xi64, #shared2, #smem, mutable>
    ttng.inval_barrier %19 : !ttg.memdesc<1xi64, #shared2, #smem, mutable>
    %20 = ttg.memdesc_index %11[%c1_i32] : !ttg.memdesc<3x1xi64, #shared2, #smem, mutable> -> !ttg.memdesc<1xi64, #shared2, #smem, mutable>
    ttng.inval_barrier %20 : !ttg.memdesc<1xi64, #shared2, #smem, mutable>
    %21 = ttg.memdesc_index %11[%c2_i32] : !ttg.memdesc<3x1xi64, #shared2, #smem, mutable> -> !ttg.memdesc<1xi64, #shared2, #smem, mutable>
    ttng.inval_barrier %21 : !ttg.memdesc<1xi64, #shared2, #smem, mutable>
    ttg.local_dealloc %11 : !ttg.memdesc<3x1xi64, #shared2, #smem, mutable>
    %22 = ttg.memdesc_index %15[%c0_i32] : !ttg.memdesc<3x1xi64, #shared2, #smem, mutable> -> !ttg.memdesc<1xi64, #shared2, #smem, mutable>
    ttng.inval_barrier %22 : !ttg.memdesc<1xi64, #shared2, #smem, mutable>
    %23 = ttg.memdesc_index %15[%c1_i32] : !ttg.memdesc<3x1xi64, #shared2, #smem, mutable> -> !ttg.memdesc<1xi64, #shared2, #smem, mutable>
    ttng.inval_barrier %23 : !ttg.memdesc<1xi64, #shared2, #smem, mutable>
    %24 = ttg.memdesc_index %15[%c2_i32] : !ttg.memdesc<3x1xi64, #shared2, #smem, mutable> -> !ttg.memdesc<1xi64, #shared2, #smem, mutable>
    ttng.inval_barrier %24 : !ttg.memdesc<1xi64, #shared2, #smem, mutable>
    ttg.local_dealloc %15 : !ttg.memdesc<3x1xi64, #shared2, #smem, mutable>
    %25 = ttg.memdesc_index %4[%c0_i32] : !ttg.memdesc<1x1xi64, #shared2, #smem, mutable> -> !ttg.memdesc<1xi64, #shared2, #smem, mutable>
    ttng.wait_barrier %25, %c0_i32 : !ttg.memdesc<1xi64, #shared2, #smem, mutable>
    %26 = ttg.memdesc_index %result[%c0_i32] : !ttg.memdesc<1x64x64xf32, #tmem, #ttng.tensor_memory, mutable> -> !ttg.memdesc<64x64xf32, #tmem, #ttng.tensor_memory, mutable>
    %result_1, %token = ttng.tmem_load %26[] : !ttg.memdesc<64x64xf32, #tmem, #ttng.tensor_memory, mutable> -> tensor<64x64xf32, #linear>
    %27 = ttg.memdesc_index %2[%c0_i32] : !ttg.memdesc<1x1xi64, #shared2, #smem, mutable> -> !ttg.memdesc<1xi64, #shared2, #smem, mutable>
    ttng.arrive_barrier %27, 1 : !ttg.memdesc<1xi64, #shared2, #smem, mutable>
    %28 = ttg.memdesc_index %2[%c0_i32] : !ttg.memdesc<1x1xi64, #shared2, #smem, mutable> -> !ttg.memdesc<1xi64, #shared2, #smem, mutable>
    ttng.inval_barrier %28 : !ttg.memdesc<1xi64, #shared2, #smem, mutable>
    ttg.local_dealloc %2 : !ttg.memdesc<1x1xi64, #shared2, #smem, mutable>
    %29 = ttg.memdesc_index %4[%c0_i32] : !ttg.memdesc<1x1xi64, #shared2, #smem, mutable> -> !ttg.memdesc<1xi64, #shared2, #smem, mutable>
    ttng.inval_barrier %29 : !ttg.memdesc<1xi64, #shared2, #smem, mutable>
    ttg.local_dealloc %4 : !ttg.memdesc<1x1xi64, #shared2, #smem, mutable>
    %30 = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 1, parent = #blocked}>>
    %31 = tt.expand_dims %30 {axis = 1 : i32} : tensor<64xi32, #ttg.slice<{dim = 1, parent = #blocked}>> -> tensor<64x1xi32, #blocked>
    %32 = arith.muli %31, %cst_0 : tensor<64x1xi32, #blocked>
    %33 = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 0, parent = #blocked}>>
    %34 = tt.expand_dims %33 {axis = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 0, parent = #blocked}>> -> tensor<1x64xi32, #blocked>
    %35 = tt.broadcast %32 : tensor<64x1xi32, #blocked> -> tensor<64x64xi32, #blocked>
    %36 = tt.broadcast %34 : tensor<1x64xi32, #blocked> -> tensor<64x64xi32, #blocked>
    %37 = arith.addi %35, %36 : tensor<64x64xi32, #blocked>
    %38 = tt.splat %arg2 : !tt.ptr<f32> -> tensor<64x64x!tt.ptr<f32>, #blocked>
    %39 = tt.addptr %38, %37 : tensor<64x64x!tt.ptr<f32>, #blocked>, tensor<64x64xi32, #blocked>
    %40 = ttg.convert_layout %result_1 : tensor<64x64xf32, #linear> -> tensor<64x64xf32, #blocked>
    tt.store %39, %40 : tensor<64x64x!tt.ptr<f32>, #blocked>
    tt.return
  }
}

