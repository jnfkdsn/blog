#blocked = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [2, 16], warpsPerCTA = [4, 1], order = [1, 0]}>
#linear = #ttg.linear<{register = [[0, 1], [0, 2], [0, 4], [0, 8], [0, 16]], lane = [[1, 0], [2, 0], [4, 0], [8, 0], [0, 32]], warp = [[16, 0], [32, 0]], block = []}>
#shared = #ttg.nvmma_shared<{swizzlingByteWidth = 64, transposed = false, elementBitWidth = 16}>
#shared1 = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16}>
#shared2 = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#smem = #ttg.shared_memory
#tmem = #ttng.tensor_memory_encoding<blockM = 64, blockN = 64, colStride = 1>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:100", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @gemm(%arg0: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %arg1: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %arg2: !tt.ptr<f32> {tt.divisibility = 16 : i32}) attributes {noinline = false} {
    %0 = ub.poison : !ttg.async.token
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
    %1 = tt.make_tensor_descriptor %arg0, [%c64_i32, %c256_i32], [%c256_i64, %c1_i64] : <f16>, <64x32xf16, #shared>
    %2 = tt.make_tensor_descriptor %arg1, [%c256_i32, %c64_i32], [%c64_i64, %c1_i64] : <f16>, <32x64xf16, #shared1>
    %result = ttng.tmem_alloc : () -> !ttg.memdesc<1x64x64xf32, #tmem, #ttng.tensor_memory, mutable>
    %3 = ttg.local_alloc : () -> !ttg.memdesc<1x1xi64, #shared2, #smem, mutable>
    %c0_i32_1 = arith.constant 0 : i32
    %4 = ttg.memdesc_index %3[%c0_i32_1] : !ttg.memdesc<1x1xi64, #shared2, #smem, mutable> -> !ttg.memdesc<1xi64, #shared2, #smem, mutable>
    ttng.init_barrier %4, 1 : !ttg.memdesc<1xi64, #shared2, #smem, mutable>
    %5 = ttg.local_alloc : () -> !ttg.memdesc<1x1xi64, #shared2, #smem, mutable>
    %c0_i32_2 = arith.constant 0 : i32
    %6 = ttg.memdesc_index %5[%c0_i32_2] : !ttg.memdesc<1x1xi64, #shared2, #smem, mutable> -> !ttg.memdesc<1xi64, #shared2, #smem, mutable>
    ttng.init_barrier %6, 1 : !ttg.memdesc<1xi64, #shared2, #smem, mutable>
    %c0_i32_3 = arith.constant 0 : i32
    %c1_i32 = arith.constant 1 : i32
    %c0_i32_4 = arith.constant 0 : i32
    %c0_i32_5 = arith.constant 0 : i32
    %c1_i32_6 = arith.constant 1 : i32
    %7 = arith.addi %c0_i32_4, %c1_i32_6 : i32
    %c1_i32_7 = arith.constant 1 : i32
    %8 = arith.cmpi eq, %7, %c1_i32_7 : i32
    %c0_i32_8 = arith.constant 0 : i32
    %9 = arith.select %8, %c0_i32_8, %7 : i32
    %c1_i32_9 = arith.constant 1 : i32
    %10 = arith.xori %c0_i32_5, %c1_i32_9 : i32
    %11 = arith.select %8, %10, %c0_i32_5 : i32
    %12 = ttg.memdesc_index %3[%9] : !ttg.memdesc<1x1xi64, #shared2, #smem, mutable> -> !ttg.memdesc<1xi64, #shared2, #smem, mutable>
    ttng.wait_barrier %12, %11 : !ttg.memdesc<1xi64, #shared2, #smem, mutable>
    %13 = ttg.memdesc_index %result[%9] : !ttg.memdesc<1x64x64xf32, #tmem, #ttng.tensor_memory, mutable> -> !ttg.memdesc<64x64xf32, #tmem, #ttng.tensor_memory, mutable>
    %14 = ttng.tmem_store %cst, %13[], %true : tensor<64x64xf32, #linear> -> !ttg.memdesc<64x64xf32, #tmem, #ttng.tensor_memory, mutable>
    %15 = ttg.local_alloc : () -> !ttg.memdesc<3x64x32xf16, #shared, #smem, mutable>
    %16 = ttg.local_alloc : () -> !ttg.memdesc<3x32x64xf16, #shared1, #smem, mutable>
    %17 = ttg.local_alloc : () -> !ttg.memdesc<3x1xi64, #shared2, #smem, mutable>
    %c0_i32_10 = arith.constant 0 : i32
    %18 = ttg.memdesc_index %17[%c0_i32_10] : !ttg.memdesc<3x1xi64, #shared2, #smem, mutable> -> !ttg.memdesc<1xi64, #shared2, #smem, mutable>
    ttng.init_barrier %18, 1 : !ttg.memdesc<1xi64, #shared2, #smem, mutable>
    %c1_i32_11 = arith.constant 1 : i32
    %19 = ttg.memdesc_index %17[%c1_i32_11] : !ttg.memdesc<3x1xi64, #shared2, #smem, mutable> -> !ttg.memdesc<1xi64, #shared2, #smem, mutable>
    ttng.init_barrier %19, 1 : !ttg.memdesc<1xi64, #shared2, #smem, mutable>
    %c2_i32 = arith.constant 2 : i32
    %20 = ttg.memdesc_index %17[%c2_i32] : !ttg.memdesc<3x1xi64, #shared2, #smem, mutable> -> !ttg.memdesc<1xi64, #shared2, #smem, mutable>
    ttng.init_barrier %20, 1 : !ttg.memdesc<1xi64, #shared2, #smem, mutable>
    %21 = ttg.local_alloc : () -> !ttg.memdesc<3x1xi64, #shared2, #smem, mutable>
    %c0_i32_12 = arith.constant 0 : i32
    %22 = ttg.memdesc_index %21[%c0_i32_12] : !ttg.memdesc<3x1xi64, #shared2, #smem, mutable> -> !ttg.memdesc<1xi64, #shared2, #smem, mutable>
    ttng.init_barrier %22, 1 : !ttg.memdesc<1xi64, #shared2, #smem, mutable>
    %c1_i32_13 = arith.constant 1 : i32
    %23 = ttg.memdesc_index %21[%c1_i32_13] : !ttg.memdesc<3x1xi64, #shared2, #smem, mutable> -> !ttg.memdesc<1xi64, #shared2, #smem, mutable>
    ttng.init_barrier %23, 1 : !ttg.memdesc<1xi64, #shared2, #smem, mutable>
    %c2_i32_14 = arith.constant 2 : i32
    %24 = ttg.memdesc_index %21[%c2_i32_14] : !ttg.memdesc<3x1xi64, #shared2, #smem, mutable> -> !ttg.memdesc<1xi64, #shared2, #smem, mutable>
    ttng.init_barrier %24, 1 : !ttg.memdesc<1xi64, #shared2, #smem, mutable>
    %c2_i32_15 = arith.constant 2 : i32
    %c1_i32_16 = arith.constant 1 : i32
    %c2_i32_17 = arith.constant 2 : i32
    %c0_i32_18 = arith.constant 0 : i32
    %25:8 = scf.for %arg3 = %c0_i32 to %c256_i32 step %c32_i32 iter_args(%arg4 = %false, %arg5 = %0, %arg6 = %9, %arg7 = %11, %arg8 = %c2_i32_17, %arg9 = %c0_i32_18, %arg10 = %c2_i32_15, %arg11 = %c1_i32_16) -> (i1, !ttg.async.token, i32, i32, i32, i32, i32, i32)  : i32 {
      %c1_i32_32 = arith.constant {loop.cluster = 2 : i32, loop.stage = 0 : i32, ttg.partition = array<i32: 2>} 1 : i32
      %54 = arith.addi %arg8, %c1_i32_32 {loop.cluster = 2 : i32, loop.stage = 0 : i32, ttg.partition = array<i32: 2>} : i32
      %c3_i32 = arith.constant {loop.cluster = 2 : i32, loop.stage = 0 : i32, ttg.partition = array<i32: 2>} 3 : i32
      %55 = arith.cmpi eq, %54, %c3_i32 {loop.cluster = 2 : i32, loop.stage = 0 : i32, ttg.partition = array<i32: 2>} : i32
      %c0_i32_33 = arith.constant {loop.cluster = 2 : i32, loop.stage = 0 : i32, ttg.partition = array<i32: 2>} 0 : i32
      %56 = arith.select %55, %c0_i32_33, %54 {loop.cluster = 2 : i32, loop.stage = 0 : i32, ttg.partition = array<i32: 2>} : i32
      %c1_i32_34 = arith.constant {loop.cluster = 2 : i32, loop.stage = 0 : i32, ttg.partition = array<i32: 2>} 1 : i32
      %57 = arith.xori %arg9, %c1_i32_34 {loop.cluster = 2 : i32, loop.stage = 0 : i32, ttg.partition = array<i32: 2>} : i32
      %58 = arith.select %55, %57, %arg9 {loop.cluster = 2 : i32, loop.stage = 0 : i32, ttg.partition = array<i32: 2>} : i32
      %59 = ttg.memdesc_index %17[%56] {loop.cluster = 2 : i32, loop.stage = 0 : i32, ttg.partition = array<i32: 2>} : !ttg.memdesc<3x1xi64, #shared2, #smem, mutable> -> !ttg.memdesc<1xi64, #shared2, #smem, mutable>
      ttng.wait_barrier %59, %58 {loop.cluster = 2 : i32, loop.stage = 0 : i32, ttg.partition = array<i32: 2>} : !ttg.memdesc<1xi64, #shared2, #smem, mutable>
      %60 = ttg.memdesc_index %15[%56] {loop.cluster = 2 : i32, loop.stage = 0 : i32, ttg.partition = array<i32: 2>} : !ttg.memdesc<3x64x32xf16, #shared, #smem, mutable> -> !ttg.memdesc<64x32xf16, #shared, #smem, mutable>
      %61 = ttg.memdesc_index %16[%56] {loop.cluster = 2 : i32, loop.stage = 0 : i32, ttg.partition = array<i32: 2>} : !ttg.memdesc<3x32x64xf16, #shared1, #smem, mutable> -> !ttg.memdesc<32x64xf16, #shared1, #smem, mutable>
      %62 = ttg.memdesc_index %21[%56] {loop.cluster = 2 : i32, loop.stage = 0 : i32, ttg.partition = array<i32: 2>} : !ttg.memdesc<3x1xi64, #shared2, #smem, mutable> -> !ttg.memdesc<1xi64, #shared2, #smem, mutable>
      %true_35 = arith.constant {loop.cluster = 2 : i32, loop.stage = 0 : i32, ttg.partition = array<i32: 2>} true
      ttng.barrier_expect %62, 8192 {loop.cluster = 2 : i32, loop.stage = 0 : i32, ttg.partition = array<i32: 2>}, %true_35 : !ttg.memdesc<1xi64, #shared2, #smem, mutable>
      ttng.async_tma_copy_global_to_local %1[%c0_i32, %arg3] %60, %62, %true_35 {loop.cluster = 2 : i32, loop.stage = 0 : i32, ttg.partition = array<i32: 2>} : !tt.tensordesc<64x32xf16, #shared>, !ttg.memdesc<1xi64, #shared2, #smem, mutable> -> !ttg.memdesc<64x32xf16, #shared, #smem, mutable>
      ttng.async_tma_copy_global_to_local %2[%arg3, %c0_i32] %61, %62, %true_35 {loop.cluster = 2 : i32, loop.stage = 0 : i32, ttg.partition = array<i32: 2>} : !tt.tensordesc<32x64xf16, #shared1>, !ttg.memdesc<1xi64, #shared2, #smem, mutable> -> !ttg.memdesc<32x64xf16, #shared1, #smem, mutable>
      %c1_i32_36 = arith.constant {loop.cluster = 0 : i32, loop.stage = 2 : i32, ttg.partition = array<i32: 1>} 1 : i32
      %63 = arith.addi %arg10, %c1_i32_36 {loop.cluster = 0 : i32, loop.stage = 2 : i32, ttg.partition = array<i32: 1>} : i32
      %c3_i32_37 = arith.constant {loop.cluster = 0 : i32, loop.stage = 2 : i32, ttg.partition = array<i32: 1>} 3 : i32
      %64 = arith.cmpi eq, %63, %c3_i32_37 {loop.cluster = 0 : i32, loop.stage = 2 : i32, ttg.partition = array<i32: 1>} : i32
      %c0_i32_38 = arith.constant {loop.cluster = 0 : i32, loop.stage = 2 : i32, ttg.partition = array<i32: 1>} 0 : i32
      %65 = arith.select %64, %c0_i32_38, %63 {loop.cluster = 0 : i32, loop.stage = 2 : i32, ttg.partition = array<i32: 1>} : i32
      %c1_i32_39 = arith.constant {loop.cluster = 0 : i32, loop.stage = 2 : i32, ttg.partition = array<i32: 1>} 1 : i32
      %66 = arith.xori %arg11, %c1_i32_39 {loop.cluster = 0 : i32, loop.stage = 2 : i32, ttg.partition = array<i32: 1>} : i32
      %67 = arith.select %64, %66, %arg11 {loop.cluster = 0 : i32, loop.stage = 2 : i32, ttg.partition = array<i32: 1>} : i32
      %68 = ttg.memdesc_index %21[%65] {loop.cluster = 0 : i32, loop.stage = 2 : i32, ttg.partition = array<i32: 1>} : !ttg.memdesc<3x1xi64, #shared2, #smem, mutable> -> !ttg.memdesc<1xi64, #shared2, #smem, mutable>
      ttng.wait_barrier %68, %67 {loop.cluster = 0 : i32, loop.stage = 2 : i32, ttg.partition = array<i32: 1>} : !ttg.memdesc<1xi64, #shared2, #smem, mutable>
      %69 = ttg.memdesc_index %15[%65] {loop.cluster = 0 : i32, loop.stage = 2 : i32, ttg.partition = array<i32: 1>} : !ttg.memdesc<3x64x32xf16, #shared, #smem, mutable> -> !ttg.memdesc<64x32xf16, #shared, #smem, mutable>
      %70 = ttg.memdesc_index %16[%65] {loop.cluster = 0 : i32, loop.stage = 2 : i32, ttg.partition = array<i32: 1>} : !ttg.memdesc<3x32x64xf16, #shared1, #smem, mutable> -> !ttg.memdesc<32x64xf16, #shared1, #smem, mutable>
      %71 = ttg.memdesc_index %result[%arg6] {loop.cluster = 0 : i32, loop.stage = 2 : i32, ttg.partition = array<i32: 1>} : !ttg.memdesc<1x64x64xf32, #tmem, #ttng.tensor_memory, mutable> -> !ttg.memdesc<64x64xf32, #tmem, #ttng.tensor_memory, mutable>
      %72 = ttng.tc_gen5_mma %69, %70, %71[], %arg4, %true {is_async, loop.cluster = 0 : i32, loop.stage = 2 : i32, tt.self_latency = 0 : i32, ttg.partition = array<i32: 1>} : !ttg.memdesc<64x32xf16, #shared, #smem, mutable>, !ttg.memdesc<32x64xf16, #shared1, #smem, mutable>, !ttg.memdesc<64x64xf32, #tmem, #ttng.tensor_memory, mutable>
      %73 = ttg.memdesc_index %17[%65] {loop.cluster = 0 : i32, loop.stage = 2 : i32, ttg.partition = array<i32: 1>} : !ttg.memdesc<3x1xi64, #shared2, #smem, mutable> -> !ttg.memdesc<1xi64, #shared2, #smem, mutable>
      ttng.tc_gen5_commit %73 {loop.cluster = 0 : i32, loop.stage = 2 : i32, ttg.partition = array<i32: 1>} : !ttg.memdesc<1xi64, #shared2, #smem, mutable>
      scf.yield {ttg.partition = array<i32: 1, 2>} %true, %arg5, %arg6, %arg7, %56, %58, %65, %67 : i1, !ttg.async.token, i32, i32, i32, i32, i32, i32
    } {tt.scheduled_max_stage = 2 : i32, tt.warp_specialize, ttg.partition = array<i32: 1, 2>, ttg.partition.outputs = [array<i32: 1>, array<i32: 1>, array<i32: 1>, array<i32: 1>, array<i32: 2>, array<i32: 2>, array<i32: 1>, array<i32: 1>], ttg.partition.stages = [0 : i32, 1 : i32, 0 : i32], ttg.warp_specialize.tag = 0 : i32}
    %c0_i32_19 = arith.constant 0 : i32
    %26 = ttg.memdesc_index %17[%c0_i32_19] : !ttg.memdesc<3x1xi64, #shared2, #smem, mutable> -> !ttg.memdesc<1xi64, #shared2, #smem, mutable>
    ttng.inval_barrier %26 : !ttg.memdesc<1xi64, #shared2, #smem, mutable>
    %c1_i32_20 = arith.constant 1 : i32
    %27 = ttg.memdesc_index %17[%c1_i32_20] : !ttg.memdesc<3x1xi64, #shared2, #smem, mutable> -> !ttg.memdesc<1xi64, #shared2, #smem, mutable>
    ttng.inval_barrier %27 : !ttg.memdesc<1xi64, #shared2, #smem, mutable>
    %c2_i32_21 = arith.constant 2 : i32
    %28 = ttg.memdesc_index %17[%c2_i32_21] : !ttg.memdesc<3x1xi64, #shared2, #smem, mutable> -> !ttg.memdesc<1xi64, #shared2, #smem, mutable>
    ttng.inval_barrier %28 : !ttg.memdesc<1xi64, #shared2, #smem, mutable>
    ttg.local_dealloc %17 : !ttg.memdesc<3x1xi64, #shared2, #smem, mutable>
    %c0_i32_22 = arith.constant 0 : i32
    %29 = ttg.memdesc_index %21[%c0_i32_22] : !ttg.memdesc<3x1xi64, #shared2, #smem, mutable> -> !ttg.memdesc<1xi64, #shared2, #smem, mutable>
    ttng.inval_barrier %29 : !ttg.memdesc<1xi64, #shared2, #smem, mutable>
    %c1_i32_23 = arith.constant 1 : i32
    %30 = ttg.memdesc_index %21[%c1_i32_23] : !ttg.memdesc<3x1xi64, #shared2, #smem, mutable> -> !ttg.memdesc<1xi64, #shared2, #smem, mutable>
    ttng.inval_barrier %30 : !ttg.memdesc<1xi64, #shared2, #smem, mutable>
    %c2_i32_24 = arith.constant 2 : i32
    %31 = ttg.memdesc_index %21[%c2_i32_24] : !ttg.memdesc<3x1xi64, #shared2, #smem, mutable> -> !ttg.memdesc<1xi64, #shared2, #smem, mutable>
    ttng.inval_barrier %31 : !ttg.memdesc<1xi64, #shared2, #smem, mutable>
    ttg.local_dealloc %21 : !ttg.memdesc<3x1xi64, #shared2, #smem, mutable>
    %32 = ttg.memdesc_index %5[%25#2] {ttg.partition = array<i32: 1>, ttg.warp_specialize.tag = 0 : i32} : !ttg.memdesc<1x1xi64, #shared2, #smem, mutable> -> !ttg.memdesc<1xi64, #shared2, #smem, mutable>
    ttng.tc_gen5_commit %32 {ttg.partition = array<i32: 1>, ttg.warp_specialize.tag = 0 : i32} : !ttg.memdesc<1xi64, #shared2, #smem, mutable>
    %c1_i32_25 = arith.constant 1 : i32
    %33 = arith.addi %c0_i32_3, %c1_i32_25 : i32
    %c1_i32_26 = arith.constant 1 : i32
    %34 = arith.cmpi eq, %33, %c1_i32_26 : i32
    %c0_i32_27 = arith.constant 0 : i32
    %35 = arith.select %34, %c0_i32_27, %33 : i32
    %c1_i32_28 = arith.constant 1 : i32
    %36 = arith.xori %c1_i32, %c1_i32_28 : i32
    %37 = arith.select %34, %36, %c1_i32 : i32
    %38 = ttg.memdesc_index %5[%35] : !ttg.memdesc<1x1xi64, #shared2, #smem, mutable> -> !ttg.memdesc<1xi64, #shared2, #smem, mutable>
    ttng.wait_barrier %38, %37 : !ttg.memdesc<1xi64, #shared2, #smem, mutable>
    %39 = ttg.memdesc_index %result[%35] : !ttg.memdesc<1x64x64xf32, #tmem, #ttng.tensor_memory, mutable> -> !ttg.memdesc<64x64xf32, #tmem, #ttng.tensor_memory, mutable>
    %result_29, %token = ttng.tmem_load %39[] : !ttg.memdesc<64x64xf32, #tmem, #ttng.tensor_memory, mutable> -> tensor<64x64xf32, #linear>
    %40 = ttg.memdesc_index %3[%35] : !ttg.memdesc<1x1xi64, #shared2, #smem, mutable> -> !ttg.memdesc<1xi64, #shared2, #smem, mutable>
    ttng.arrive_barrier %40, 1 : !ttg.memdesc<1xi64, #shared2, #smem, mutable>
    %c0_i32_30 = arith.constant 0 : i32
    %41 = ttg.memdesc_index %3[%c0_i32_30] : !ttg.memdesc<1x1xi64, #shared2, #smem, mutable> -> !ttg.memdesc<1xi64, #shared2, #smem, mutable>
    ttng.inval_barrier %41 : !ttg.memdesc<1xi64, #shared2, #smem, mutable>
    ttg.local_dealloc %3 : !ttg.memdesc<1x1xi64, #shared2, #smem, mutable>
    %c0_i32_31 = arith.constant 0 : i32
    %42 = ttg.memdesc_index %5[%c0_i32_31] : !ttg.memdesc<1x1xi64, #shared2, #smem, mutable> -> !ttg.memdesc<1xi64, #shared2, #smem, mutable>
    ttng.inval_barrier %42 : !ttg.memdesc<1xi64, #shared2, #smem, mutable>
    ttg.local_dealloc %5 : !ttg.memdesc<1x1xi64, #shared2, #smem, mutable>
    %43 = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 1, parent = #blocked}>>
    %44 = tt.expand_dims %43 {axis = 1 : i32} : tensor<64xi32, #ttg.slice<{dim = 1, parent = #blocked}>> -> tensor<64x1xi32, #blocked>
    %45 = arith.muli %44, %cst_0 : tensor<64x1xi32, #blocked>
    %46 = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 0, parent = #blocked}>>
    %47 = tt.expand_dims %46 {axis = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 0, parent = #blocked}>> -> tensor<1x64xi32, #blocked>
    %48 = tt.broadcast %45 : tensor<64x1xi32, #blocked> -> tensor<64x64xi32, #blocked>
    %49 = tt.broadcast %47 : tensor<1x64xi32, #blocked> -> tensor<64x64xi32, #blocked>
    %50 = arith.addi %48, %49 : tensor<64x64xi32, #blocked>
    %51 = tt.splat %arg2 : !tt.ptr<f32> -> tensor<64x64x!tt.ptr<f32>, #blocked>
    %52 = tt.addptr %51, %50 : tensor<64x64x!tt.ptr<f32>, #blocked>, tensor<64x64xi32, #blocked>
    %53 = ttg.convert_layout %result_29 : tensor<64x64xf32, #linear> -> tensor<64x64xf32, #blocked>
    tt.store %52, %53 : tensor<64x64x!tt.ptr<f32>, #blocked>
    tt.return
  }
}

