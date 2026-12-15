#blocked = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [8, 4], warpsPerCTA = [4, 1], order = [1, 0]}>
#blocked1 = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [4, 8], warpsPerCTA = [4, 1], order = [1, 0]}>
#blocked2 = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
#mma = #ttg.nvidia_mma<{versionMajor = 2, versionMinor = 0, warpsPerCTA = [2, 2], instrShape = [16, 8]}>
#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#shared1 = #ttg.swizzled_shared<{vec = 8, perPhase = 2, maxPhase = 4, order = [1, 0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:89", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @gather_tiles(%arg0: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %arg1: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %arg2: !tt.ptr<i32> {tt.divisibility = 16 : i32}, %arg3: !tt.ptr<f32> {tt.divisibility = 16 : i32}, %arg4: i32) attributes {noinline = false} {
    %cst = arith.constant dense<256> : tensor<32x1xi32, #blocked>
    %cst_0 = arith.constant dense<32> : tensor<32x1xi32, #blocked1>
    %cst_1 = arith.constant dense<32> : tensor<32x1xi32, #blocked>
    %c0_i32 = arith.constant 0 : i32
    %c1_i32 = arith.constant 1 : i32
    %c32_i32 = arith.constant 32 : i32
    %cst_2 = arith.constant dense<0.000000e+00> : tensor<32x32xf32, #mma>
    %0 = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked}>>
    %1 = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked}>>
    %2 = tt.expand_dims %1 {axis = 1 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked}>> -> tensor<32x1xi32, #blocked>
    %3 = arith.muli %2, %cst : tensor<32x1xi32, #blocked>
    %4 = tt.splat %arg0 : !tt.ptr<f16> -> tensor<32x1x!tt.ptr<f16>, #blocked>
    %5 = tt.addptr %4, %3 : tensor<32x1x!tt.ptr<f16>, #blocked>, tensor<32x1xi32, #blocked>
    %6 = tt.broadcast %5 : tensor<32x1x!tt.ptr<f16>, #blocked> -> tensor<32x32x!tt.ptr<f16>, #blocked>
    %7 = tt.splat %arg1 : !tt.ptr<f16> -> tensor<32x1x!tt.ptr<f16>, #blocked>
    %8 = tt.expand_dims %0 {axis = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked}>> -> tensor<1x32xi32, #blocked>
    %9 = tt.broadcast %8 : tensor<1x32xi32, #blocked> -> tensor<32x32xi32, #blocked>
    %10 = ttg.local_alloc : () -> !ttg.memdesc<1x1xi32, #shared, #smem, mutable>
    %11 = ttg.local_alloc : () -> !ttg.memdesc<1x32x32xf16, #shared1, #smem, mutable>
    %12 = ttg.local_alloc : () -> !ttg.memdesc<1x32x32xf16, #shared1, #smem, mutable>
    %c-1_i32 = arith.constant -1 : i32
    %c0_i32_3 = arith.constant 0 : i32
    %c1_i32_4 = arith.constant 1 : i32
    %13:3 = scf.for %arg5 = %c0_i32 to %arg4 step %c1_i32 iter_args(%arg6 = %cst_2, %arg7 = %c-1_i32, %arg8 = %c-1_i32) -> (tensor<32x32xf32, #mma>, i32, i32)  : i32 {
      %c1_i32_5 = arith.constant {loop.cluster = 2 : i32, loop.stage = 0 : i32} 1 : i32
      %26 = arith.addi %arg7, %c1_i32_4 {loop.cluster = 2 : i32, loop.stage = 0 : i32} : i32
      %27 = arith.cmpi sge, %26, %c1_i32_5 {loop.cluster = 2 : i32, loop.stage = 0 : i32} : i32
      %28 = arith.select %27, %c0_i32_3, %26 {loop.cluster = 2 : i32, loop.stage = 0 : i32} : i32
      %29 = arith.addi %arg8, %c1_i32_4 {loop.cluster = 1 : i32, loop.stage = 1 : i32} : i32
      %30 = arith.cmpi sge, %29, %c1_i32_5 {loop.cluster = 1 : i32, loop.stage = 1 : i32} : i32
      %31 = arith.select %30, %c0_i32_3, %29 {loop.cluster = 1 : i32, loop.stage = 1 : i32} : i32
      %32 = tt.addptr %arg2, %arg5 {loop.cluster = 2 : i32, loop.stage = 0 : i32} : !tt.ptr<i32>, i32
      %33 = tt.splat %32 {loop.cluster = 2 : i32, loop.stage = 0 : i32} : !tt.ptr<i32> -> tensor<1x!tt.ptr<i32>, #blocked2>
      %34 = ttg.memdesc_index %10[%28] {loop.cluster = 2 : i32, loop.stage = 0 : i32} : !ttg.memdesc<1x1xi32, #shared, #smem, mutable> -> !ttg.memdesc<1xi32, #shared, #smem, mutable>
      %35 = ttg.async_copy_global_to_local %33, %34 {loop.cluster = 2 : i32, loop.stage = 0 : i32} : tensor<1x!tt.ptr<i32>, #blocked2> -> <1xi32, #shared, #smem, mutable>
      %36 = ttg.async_commit_group tokens %35 {loop.cluster = 2 : i32, loop.stage = 0 : i32}
      %37 = ttg.async_wait %36 {loop.cluster = 1 : i32, loop.stage = 1 : i32, num = 0 : i32}
      %38 = ttg.memdesc_index %10[%31] {loop.cluster = 1 : i32, loop.stage = 1 : i32} : !ttg.memdesc<1x1xi32, #shared, #smem, mutable> -> !ttg.memdesc<1xi32, #shared, #smem, mutable>
      %39 = ttg.local_load %38 token %37 {loop.cluster = 1 : i32, loop.stage = 1 : i32} : !ttg.memdesc<1xi32, #shared, #smem, mutable> -> tensor<1xi32, #blocked2>
      %40 = tt.unsplat %39 {loop.cluster = 1 : i32, loop.stage = 1 : i32} : tensor<1xi32, #blocked2>
      %41 = arith.muli %40, %c32_i32 {loop.cluster = 1 : i32, loop.stage = 1 : i32} : i32
      %42 = tt.splat %41 {loop.cluster = 1 : i32, loop.stage = 1 : i32} : i32 -> tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked}>>
      %43 = tt.splat %41 {loop.cluster = 1 : i32, loop.stage = 1 : i32} : i32 -> tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked}>>
      %44 = arith.addi %42, %0 {loop.cluster = 1 : i32, loop.stage = 1 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked}>>
      %45 = arith.addi %43, %1 {loop.cluster = 1 : i32, loop.stage = 1 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked}>>
      %46 = tt.expand_dims %44 {axis = 0 : i32, loop.cluster = 1 : i32, loop.stage = 1 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked}>> -> tensor<1x32xi32, #blocked>
      %47 = tt.broadcast %46 {loop.cluster = 1 : i32, loop.stage = 1 : i32} : tensor<1x32xi32, #blocked> -> tensor<32x32xi32, #blocked>
      %48 = tt.addptr %6, %47 {loop.cluster = 1 : i32, loop.stage = 1 : i32} : tensor<32x32x!tt.ptr<f16>, #blocked>, tensor<32x32xi32, #blocked>
      %49 = ttg.memdesc_index %11[%28] {loop.cluster = 1 : i32, loop.stage = 1 : i32} : !ttg.memdesc<1x32x32xf16, #shared1, #smem, mutable> -> !ttg.memdesc<32x32xf16, #shared1, #smem, mutable>
      %50 = ttg.async_copy_global_to_local %48, %49 {contiguity = 8 : i32, loop.cluster = 1 : i32, loop.stage = 1 : i32} : tensor<32x32x!tt.ptr<f16>, #blocked> -> <32x32xf16, #shared1, #smem, mutable>
      %51 = ttg.async_commit_group tokens %50 {loop.cluster = 1 : i32, loop.stage = 1 : i32}
      %52 = ttg.async_wait %51 {loop.cluster = 0 : i32, loop.stage = 2 : i32, num = 0 : i32}
      %53 = ttg.memdesc_index %11[%31] {loop.cluster = 0 : i32, loop.stage = 2 : i32} : !ttg.memdesc<1x32x32xf16, #shared1, #smem, mutable> -> !ttg.memdesc<32x32xf16, #shared1, #smem, mutable>
      %54 = ttg.local_load %53 token %52 {loop.cluster = 0 : i32, loop.stage = 2 : i32} : !ttg.memdesc<32x32xf16, #shared1, #smem, mutable> -> tensor<32x32xf16, #blocked>
      %55 = tt.expand_dims %45 {axis = 1 : i32, loop.cluster = 1 : i32, loop.stage = 1 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked}>> -> tensor<32x1xi32, #blocked>
      %56 = arith.muli %55, %cst_1 {loop.cluster = 1 : i32, loop.stage = 1 : i32} : tensor<32x1xi32, #blocked>
      %57 = tt.addptr %7, %56 {loop.cluster = 1 : i32, loop.stage = 1 : i32} : tensor<32x1x!tt.ptr<f16>, #blocked>, tensor<32x1xi32, #blocked>
      %58 = tt.broadcast %57 {loop.cluster = 1 : i32, loop.stage = 1 : i32} : tensor<32x1x!tt.ptr<f16>, #blocked> -> tensor<32x32x!tt.ptr<f16>, #blocked>
      %59 = tt.addptr %58, %9 {loop.cluster = 1 : i32, loop.stage = 1 : i32} : tensor<32x32x!tt.ptr<f16>, #blocked>, tensor<32x32xi32, #blocked>
      %60 = ttg.memdesc_index %12[%28] {loop.cluster = 1 : i32, loop.stage = 1 : i32} : !ttg.memdesc<1x32x32xf16, #shared1, #smem, mutable> -> !ttg.memdesc<32x32xf16, #shared1, #smem, mutable>
      %61 = ttg.async_copy_global_to_local %59, %60 {contiguity = 8 : i32, loop.cluster = 1 : i32, loop.stage = 1 : i32} : tensor<32x32x!tt.ptr<f16>, #blocked> -> <32x32xf16, #shared1, #smem, mutable>
      %62 = ttg.async_commit_group tokens %61 {loop.cluster = 1 : i32, loop.stage = 1 : i32}
      %63 = ttg.async_wait %62 {loop.cluster = 0 : i32, loop.stage = 2 : i32, num = 0 : i32}
      %64 = ttg.memdesc_index %12[%31] {loop.cluster = 0 : i32, loop.stage = 2 : i32} : !ttg.memdesc<1x32x32xf16, #shared1, #smem, mutable> -> !ttg.memdesc<32x32xf16, #shared1, #smem, mutable>
      %65 = ttg.local_load %64 token %63 {loop.cluster = 0 : i32, loop.stage = 2 : i32} : !ttg.memdesc<32x32xf16, #shared1, #smem, mutable> -> tensor<32x32xf16, #blocked>
      %66 = ttg.convert_layout %54 {loop.cluster = 0 : i32, loop.stage = 2 : i32} : tensor<32x32xf16, #blocked> -> tensor<32x32xf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 2}>>
      %67 = ttg.convert_layout %65 {loop.cluster = 0 : i32, loop.stage = 2 : i32} : tensor<32x32xf16, #blocked> -> tensor<32x32xf16, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 2}>>
      %68 = tt.dot %66, %67, %arg6, inputPrecision = tf32 {loop.cluster = 0 : i32, loop.stage = 2 : i32} : tensor<32x32xf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 2}>> * tensor<32x32xf16, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 2}>> -> tensor<32x32xf32, #mma>
      scf.yield %68, %28, %31 : tensor<32x32xf32, #mma>, i32, i32
    } {tt.scheduled_max_stage = 2 : i32}
    %14 = ttg.async_wait {num = 0 : i32}
    ttg.local_dealloc %12 : !ttg.memdesc<1x32x32xf16, #shared1, #smem, mutable>
    ttg.local_dealloc %11 : !ttg.memdesc<1x32x32xf16, #shared1, #smem, mutable>
    ttg.local_dealloc %10 : !ttg.memdesc<1x1xi32, #shared, #smem, mutable>
    %15 = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked1}>>
    %16 = tt.expand_dims %15 {axis = 1 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked1}>> -> tensor<32x1xi32, #blocked1>
    %17 = arith.muli %16, %cst_0 : tensor<32x1xi32, #blocked1>
    %18 = tt.splat %arg3 : !tt.ptr<f32> -> tensor<32x1x!tt.ptr<f32>, #blocked1>
    %19 = tt.addptr %18, %17 : tensor<32x1x!tt.ptr<f32>, #blocked1>, tensor<32x1xi32, #blocked1>
    %20 = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked1}>>
    %21 = tt.expand_dims %20 {axis = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked1}>> -> tensor<1x32xi32, #blocked1>
    %22 = tt.broadcast %19 : tensor<32x1x!tt.ptr<f32>, #blocked1> -> tensor<32x32x!tt.ptr<f32>, #blocked1>
    %23 = tt.broadcast %21 : tensor<1x32xi32, #blocked1> -> tensor<32x32xi32, #blocked1>
    %24 = tt.addptr %22, %23 : tensor<32x32x!tt.ptr<f32>, #blocked1>, tensor<32x32xi32, #blocked1>
    %25 = ttg.convert_layout %13#0 : tensor<32x32xf32, #mma> -> tensor<32x32xf32, #blocked1>
    tt.store %24, %25 : tensor<32x32x!tt.ptr<f32>, #blocked1>
    tt.return
  }
}

