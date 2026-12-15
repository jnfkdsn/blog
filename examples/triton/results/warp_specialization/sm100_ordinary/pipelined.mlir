#blocked = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [2, 16], warpsPerCTA = [4, 1], order = [1, 0]}>
#linear = #ttg.linear<{register = [[0, 1], [0, 2], [0, 4], [0, 8], [0, 16]], lane = [[1, 0], [2, 0], [4, 0], [8, 0], [0, 32]], warp = [[16, 0], [32, 0]], block = []}>
#shared = #ttg.nvmma_shared<{swizzlingByteWidth = 64, transposed = false, elementBitWidth = 16}>
#shared1 = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16}>
#shared2 = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#smem = #ttg.shared_memory
#tmem = #ttng.tensor_memory_encoding<blockM = 64, blockN = 64, colStride = 1>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:100", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @gemm(%arg0: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %arg1: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %arg2: !tt.ptr<f32> {tt.divisibility = 16 : i32}) attributes {noinline = false} {
    %c96_i32 = arith.constant 96 : i32
    %c160_i32 = arith.constant 160 : i32
    %c224_i32 = arith.constant 224 : i32
    %0 = ub.poison : !ttg.memdesc<64x32xf16, #shared, #smem, mutable>
    %1 = ub.poison : !ttg.memdesc<32x64xf16, #shared1, #smem, mutable>
    %2 = ub.poison : !ttg.memdesc<1xi64, #shared2, #smem, mutable>
    %3 = ub.poison : i32
    %c3_i32 = arith.constant 3 : i32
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
    %c32_i32 = arith.constant 32 : i32
    %cst_0 = arith.constant dense<64> : tensor<64x1xi32, #blocked>
    %false = arith.constant false
    %4 = tt.make_tensor_descriptor %arg0, [%c64_i32, %c256_i32], [%c256_i64, %c1_i64] : <f16>, <64x32xf16, #shared>
    %5 = tt.make_tensor_descriptor %arg1, [%c256_i32, %c64_i32], [%c64_i64, %c1_i64] : <f16>, <32x64xf16, #shared1>
    %result, %token = ttng.tmem_alloc : () -> (!ttg.memdesc<64x64xf32, #tmem, #ttng.tensor_memory, mutable>, !ttg.async.token)
    %6 = ttng.tmem_store %cst, %result[%token], %true : tensor<64x64xf32, #linear> -> !ttg.memdesc<64x64xf32, #tmem, #ttng.tensor_memory, mutable>
    %7 = ttg.local_alloc : () -> !ttg.memdesc<2x1xi64, #shared2, #smem, mutable>
    %8 = ttg.memdesc_index %7[%c0_i32] : !ttg.memdesc<2x1xi64, #shared2, #smem, mutable> -> !ttg.memdesc<1xi64, #shared2, #smem, mutable>
    ttng.init_barrier %8, 1 : !ttg.memdesc<1xi64, #shared2, #smem, mutable>
    %9 = ttg.memdesc_index %7[%c1_i32] : !ttg.memdesc<2x1xi64, #shared2, #smem, mutable> -> !ttg.memdesc<1xi64, #shared2, #smem, mutable>
    ttng.init_barrier %9, 1 : !ttg.memdesc<1xi64, #shared2, #smem, mutable>
    %10 = ttg.local_alloc : () -> !ttg.memdesc<3x64x32xf16, #shared, #smem, mutable>
    %11 = ttg.local_alloc : () -> !ttg.memdesc<3x32x64xf16, #shared1, #smem, mutable>
    %12 = ttg.local_alloc : () -> !ttg.memdesc<3x1xi64, #shared2, #smem, mutable>
    %13 = ttg.memdesc_index %12[%c0_i32] : !ttg.memdesc<3x1xi64, #shared2, #smem, mutable> -> !ttg.memdesc<1xi64, #shared2, #smem, mutable>
    ttng.init_barrier %13, 1 : !ttg.memdesc<1xi64, #shared2, #smem, mutable>
    %14 = ttg.memdesc_index %12[%c1_i32] : !ttg.memdesc<3x1xi64, #shared2, #smem, mutable> -> !ttg.memdesc<1xi64, #shared2, #smem, mutable>
    ttng.init_barrier %14, 1 : !ttg.memdesc<1xi64, #shared2, #smem, mutable>
    %15 = ttg.memdesc_index %12[%c2_i32] : !ttg.memdesc<3x1xi64, #shared2, #smem, mutable> -> !ttg.memdesc<1xi64, #shared2, #smem, mutable>
    ttng.init_barrier %15, 1 : !ttg.memdesc<1xi64, #shared2, #smem, mutable>
    %16 = ttg.memdesc_index %12[%c0_i32] : !ttg.memdesc<3x1xi64, #shared2, #smem, mutable> -> !ttg.memdesc<1xi64, #shared2, #smem, mutable>
    ttng.barrier_expect %16, 8192, %true : !ttg.memdesc<1xi64, #shared2, #smem, mutable>
    %17 = ttg.memdesc_index %10[%c0_i32] : !ttg.memdesc<3x64x32xf16, #shared, #smem, mutable> -> !ttg.memdesc<64x32xf16, #shared, #smem, mutable>
    ttng.async_tma_copy_global_to_local %4[%c0_i32, %c0_i32] %17, %16, %true : !tt.tensordesc<64x32xf16, #shared>, !ttg.memdesc<1xi64, #shared2, #smem, mutable> -> !ttg.memdesc<64x32xf16, #shared, #smem, mutable>
    %18 = ttg.memdesc_index %11[%c0_i32] : !ttg.memdesc<3x32x64xf16, #shared1, #smem, mutable> -> !ttg.memdesc<32x64xf16, #shared1, #smem, mutable>
    ttng.async_tma_copy_global_to_local %5[%c0_i32, %c0_i32] %18, %16, %true : !tt.tensordesc<32x64xf16, #shared1>, !ttg.memdesc<1xi64, #shared2, #smem, mutable> -> !ttg.memdesc<32x64xf16, #shared1, #smem, mutable>
    %19 = ttg.memdesc_index %12[%c1_i32] : !ttg.memdesc<3x1xi64, #shared2, #smem, mutable> -> !ttg.memdesc<1xi64, #shared2, #smem, mutable>
    ttng.barrier_expect %19, 8192, %true : !ttg.memdesc<1xi64, #shared2, #smem, mutable>
    %20 = ttg.memdesc_index %10[%c1_i32] : !ttg.memdesc<3x64x32xf16, #shared, #smem, mutable> -> !ttg.memdesc<64x32xf16, #shared, #smem, mutable>
    ttng.async_tma_copy_global_to_local %4[%c0_i32, %c32_i32] %20, %19, %true : !tt.tensordesc<64x32xf16, #shared>, !ttg.memdesc<1xi64, #shared2, #smem, mutable> -> !ttg.memdesc<64x32xf16, #shared, #smem, mutable>
    %21 = ttg.memdesc_index %11[%c1_i32] : !ttg.memdesc<3x32x64xf16, #shared1, #smem, mutable> -> !ttg.memdesc<32x64xf16, #shared1, #smem, mutable>
    ttng.async_tma_copy_global_to_local %5[%c32_i32, %c0_i32] %21, %19, %true : !tt.tensordesc<32x64xf16, #shared1>, !ttg.memdesc<1xi64, #shared2, #smem, mutable> -> !ttg.memdesc<32x64xf16, #shared1, #smem, mutable>
    %22 = ttg.memdesc_index %12[%c0_i32] : !ttg.memdesc<3x1xi64, #shared2, #smem, mutable> -> !ttg.memdesc<1xi64, #shared2, #smem, mutable>
    ttng.wait_barrier %22, %c0_i32, %true : !ttg.memdesc<1xi64, #shared2, #smem, mutable>
    %23 = ttg.memdesc_index %11[%c0_i32] : !ttg.memdesc<3x32x64xf16, #shared1, #smem, mutable> -> !ttg.memdesc<32x64xf16, #shared1, #smem, mutable>
    %24 = ttg.memdesc_index %10[%c0_i32] : !ttg.memdesc<3x64x32xf16, #shared, #smem, mutable> -> !ttg.memdesc<64x32xf16, #shared, #smem, mutable>
    %25 = ttg.memdesc_index %7[%c0_i32] : !ttg.memdesc<2x1xi64, #shared2, #smem, mutable> -> !ttg.memdesc<1xi64, #shared2, #smem, mutable>
    %26 = ttng.tc_gen5_mma %24, %23, %result[%6], %false, %true, %25[%true] {is_async} : !ttg.memdesc<64x32xf16, #shared, #smem, mutable>, !ttg.memdesc<32x64xf16, #shared1, #smem, mutable>, !ttg.memdesc<64x64xf32, #tmem, #ttng.tensor_memory, mutable>, !ttg.memdesc<1xi64, #shared2, #smem, mutable>
    %27 = ttg.memdesc_index %12[%c2_i32] : !ttg.memdesc<3x1xi64, #shared2, #smem, mutable> -> !ttg.memdesc<1xi64, #shared2, #smem, mutable>
    ttng.barrier_expect %27, 8192, %true : !ttg.memdesc<1xi64, #shared2, #smem, mutable>
    %28 = ttg.memdesc_index %10[%c2_i32] : !ttg.memdesc<3x64x32xf16, #shared, #smem, mutable> -> !ttg.memdesc<64x32xf16, #shared, #smem, mutable>
    ttng.async_tma_copy_global_to_local %4[%c0_i32, %c64_i32] %28, %27, %true : !tt.tensordesc<64x32xf16, #shared>, !ttg.memdesc<1xi64, #shared2, #smem, mutable> -> !ttg.memdesc<64x32xf16, #shared, #smem, mutable>
    %29 = ttg.memdesc_index %11[%c2_i32] : !ttg.memdesc<3x32x64xf16, #shared1, #smem, mutable> -> !ttg.memdesc<32x64xf16, #shared1, #smem, mutable>
    ttng.async_tma_copy_global_to_local %5[%c64_i32, %c0_i32] %29, %27, %true : !tt.tensordesc<32x64xf16, #shared1>, !ttg.memdesc<1xi64, #shared2, #smem, mutable> -> !ttg.memdesc<32x64xf16, #shared1, #smem, mutable>
    %30:13 = scf.for %arg3 = %c0_i32 to %c224_i32 step %c32_i32 iter_args(%arg4 = %false, %arg5 = %26, %arg6 = %c0_i32, %arg7 = %c1_i32, %arg8 = %c2_i32, %arg9 = %c0_i32, %arg10 = %c0_i32, %arg11 = %c3_i32, %arg12 = %c3_i32, %arg13 = %25, %arg14 = %c0_i32, %arg15 = %24, %arg16 = %23) -> (i1, !ttg.async.token, i32, i32, i32, i32, i32, i32, i32, !ttg.memdesc<1xi64, #shared2, #smem, mutable>, i32, !ttg.memdesc<64x32xf16, #shared, #smem, mutable>, !ttg.memdesc<32x64xf16, #shared1, #smem, mutable>)  : i32 {
      %48 = arith.cmpi slt, %arg3, %c160_i32 : i32
      %49 = arith.addi %arg9, %c1_i32 : i32
      %50 = arith.cmpi sge, %49, %arg11 : i32
      %51 = arith.select %50, %c0_i32, %49 : i32
      %52 = arith.xori %arg10, %c1_i32 : i32
      %53 = arith.select %50, %52, %arg10 : i32
      %54 = ttg.memdesc_index %12[%51] : !ttg.memdesc<3x1xi64, #shared2, #smem, mutable> -> !ttg.memdesc<1xi64, #shared2, #smem, mutable>
      ttng.wait_barrier %54, %53, %true : !ttg.memdesc<1xi64, #shared2, #smem, mutable>
      %55 = ttg.memdesc_index %11[%51] : !ttg.memdesc<3x32x64xf16, #shared1, #smem, mutable> -> !ttg.memdesc<32x64xf16, #shared1, #smem, mutable>
      %56 = ttg.memdesc_index %10[%51] : !ttg.memdesc<3x64x32xf16, #shared, #smem, mutable> -> !ttg.memdesc<64x32xf16, #shared, #smem, mutable>
      %57 = ttg.memdesc_index %7[%arg7] : !ttg.memdesc<2x1xi64, #shared2, #smem, mutable> -> !ttg.memdesc<1xi64, #shared2, #smem, mutable>
      %58 = ttng.tc_gen5_mma %56, %55, %result[%arg5], %true, %true, %57[%true] {is_async} : !ttg.memdesc<64x32xf16, #shared, #smem, mutable>, !ttg.memdesc<32x64xf16, #shared1, #smem, mutable>, !ttg.memdesc<64x64xf32, #tmem, #ttng.tensor_memory, mutable>, !ttg.memdesc<1xi64, #shared2, #smem, mutable>
      ttng.wait_barrier %arg13, %arg14 deps %arg15, %arg16 : !ttg.memdesc<1xi64, #shared2, #smem, mutable>, !ttg.memdesc<64x32xf16, #shared, #smem, mutable>, !ttg.memdesc<32x64xf16, #shared1, #smem, mutable>
      %59 = arith.xori %arg6, %c1_i32 : i32
      %60 = arith.addi %arg7, %c1_i32 : i32
      %61 = arith.cmpi sge, %60, %c2_i32 : i32
      %62 = arith.select %61, %c0_i32, %60 : i32
      %63 = arith.select %61, %59, %arg6 : i32
      %64 = arith.addi %arg8, %c1_i32 : i32
      %65 = arith.cmpi sge, %64, %c3_i32 : i32
      %66 = arith.select %65, %c0_i32, %64 : i32
      %67 = ttg.memdesc_index %12[%66] : !ttg.memdesc<3x1xi64, #shared2, #smem, mutable> -> !ttg.memdesc<1xi64, #shared2, #smem, mutable>
      ttng.barrier_expect %67, 8192, %48 : !ttg.memdesc<1xi64, #shared2, #smem, mutable>
      %68 = ttg.memdesc_index %10[%66] : !ttg.memdesc<3x64x32xf16, #shared, #smem, mutable> -> !ttg.memdesc<64x32xf16, #shared, #smem, mutable>
      %69 = arith.addi %arg3, %c96_i32 : i32
      ttng.async_tma_copy_global_to_local %4[%c0_i32, %69] %68, %67, %48 : !tt.tensordesc<64x32xf16, #shared>, !ttg.memdesc<1xi64, #shared2, #smem, mutable> -> !ttg.memdesc<64x32xf16, #shared, #smem, mutable>
      %70 = ttg.memdesc_index %11[%66] : !ttg.memdesc<3x32x64xf16, #shared1, #smem, mutable> -> !ttg.memdesc<32x64xf16, #shared1, #smem, mutable>
      %71 = arith.addi %arg3, %c96_i32 : i32
      ttng.async_tma_copy_global_to_local %5[%71, %c0_i32] %70, %67, %48 : !tt.tensordesc<32x64xf16, #shared1>, !ttg.memdesc<1xi64, #shared2, #smem, mutable> -> !ttg.memdesc<32x64xf16, #shared1, #smem, mutable>
      scf.yield %true, %58, %63, %62, %66, %51, %53, %arg12, %c3_i32, %57, %arg6, %56, %55 : i1, !ttg.async.token, i32, i32, i32, i32, i32, i32, i32, !ttg.memdesc<1xi64, #shared2, #smem, mutable>, i32, !ttg.memdesc<64x32xf16, #shared, #smem, mutable>, !ttg.memdesc<32x64xf16, #shared1, #smem, mutable>
    }
    %31:13 = scf.if %true -> (i1, !ttg.async.token, i32, i32, i32, i32, i32, i32, i32, !ttg.memdesc<1xi64, #shared2, #smem, mutable>, i32, !ttg.memdesc<64x32xf16, #shared, #smem, mutable>, !ttg.memdesc<32x64xf16, #shared1, #smem, mutable>) {
      ttng.wait_barrier %30#9, %30#10 deps %30#11, %30#12 : !ttg.memdesc<1xi64, #shared2, #smem, mutable>, !ttg.memdesc<64x32xf16, #shared, #smem, mutable>, !ttg.memdesc<32x64xf16, #shared1, #smem, mutable>
      scf.yield %true, %30#1, %3, %3, %3, %3, %3, %30#8, %3, %2, %30#2, %0, %1 : i1, !ttg.async.token, i32, i32, i32, i32, i32, i32, i32, !ttg.memdesc<1xi64, #shared2, #smem, mutable>, i32, !ttg.memdesc<64x32xf16, #shared, #smem, mutable>, !ttg.memdesc<32x64xf16, #shared1, #smem, mutable>
    } else {
      scf.yield %30#0, %30#1, %30#2, %30#3, %30#4, %30#5, %30#6, %30#7, %30#8, %30#9, %30#10, %30#11, %30#12 : i1, !ttg.async.token, i32, i32, i32, i32, i32, i32, i32, !ttg.memdesc<1xi64, #shared2, #smem, mutable>, i32, !ttg.memdesc<64x32xf16, #shared, #smem, mutable>, !ttg.memdesc<32x64xf16, #shared1, #smem, mutable>
    }
    %32 = ttg.memdesc_index %12[%c0_i32] : !ttg.memdesc<3x1xi64, #shared2, #smem, mutable> -> !ttg.memdesc<1xi64, #shared2, #smem, mutable>
    ttng.inval_barrier %32 : !ttg.memdesc<1xi64, #shared2, #smem, mutable>
    %33 = ttg.memdesc_index %12[%c1_i32] : !ttg.memdesc<3x1xi64, #shared2, #smem, mutable> -> !ttg.memdesc<1xi64, #shared2, #smem, mutable>
    ttng.inval_barrier %33 : !ttg.memdesc<1xi64, #shared2, #smem, mutable>
    %34 = ttg.memdesc_index %12[%c2_i32] : !ttg.memdesc<3x1xi64, #shared2, #smem, mutable> -> !ttg.memdesc<1xi64, #shared2, #smem, mutable>
    ttng.inval_barrier %34 : !ttg.memdesc<1xi64, #shared2, #smem, mutable>
    ttg.local_dealloc %12 : !ttg.memdesc<3x1xi64, #shared2, #smem, mutable>
    ttg.local_dealloc %11 : !ttg.memdesc<3x32x64xf16, #shared1, #smem, mutable>
    ttg.local_dealloc %10 : !ttg.memdesc<3x64x32xf16, #shared, #smem, mutable>
    %35 = ttg.memdesc_index %7[%c0_i32] : !ttg.memdesc<2x1xi64, #shared2, #smem, mutable> -> !ttg.memdesc<1xi64, #shared2, #smem, mutable>
    ttng.inval_barrier %35 : !ttg.memdesc<1xi64, #shared2, #smem, mutable>
    %36 = ttg.memdesc_index %7[%c1_i32] : !ttg.memdesc<2x1xi64, #shared2, #smem, mutable> -> !ttg.memdesc<1xi64, #shared2, #smem, mutable>
    ttng.inval_barrier %36 : !ttg.memdesc<1xi64, #shared2, #smem, mutable>
    ttg.local_dealloc %7 : !ttg.memdesc<2x1xi64, #shared2, #smem, mutable>
    %result_1, %token_2 = ttng.tmem_load %result[%31#1] : !ttg.memdesc<64x64xf32, #tmem, #ttng.tensor_memory, mutable> -> tensor<64x64xf32, #linear>
    %37 = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 1, parent = #blocked}>>
    %38 = tt.expand_dims %37 {axis = 1 : i32} : tensor<64xi32, #ttg.slice<{dim = 1, parent = #blocked}>> -> tensor<64x1xi32, #blocked>
    %39 = arith.muli %38, %cst_0 : tensor<64x1xi32, #blocked>
    %40 = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 0, parent = #blocked}>>
    %41 = tt.expand_dims %40 {axis = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 0, parent = #blocked}>> -> tensor<1x64xi32, #blocked>
    %42 = tt.broadcast %39 : tensor<64x1xi32, #blocked> -> tensor<64x64xi32, #blocked>
    %43 = tt.broadcast %41 : tensor<1x64xi32, #blocked> -> tensor<64x64xi32, #blocked>
    %44 = arith.addi %42, %43 : tensor<64x64xi32, #blocked>
    %45 = tt.splat %arg2 : !tt.ptr<f32> -> tensor<64x64x!tt.ptr<f32>, #blocked>
    %46 = tt.addptr %45, %44 : tensor<64x64x!tt.ptr<f32>, #blocked>, tensor<64x64xi32, #blocked>
    %47 = ttg.convert_layout %result_1 : tensor<64x64xf32, #linear> -> tensor<64x64xf32, #blocked>
    tt.store %46, %47 : tensor<64x64x!tt.ptr<f32>, #blocked>
    tt.return
  }
}

