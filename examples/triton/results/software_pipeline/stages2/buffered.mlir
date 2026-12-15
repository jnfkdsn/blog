#blocked = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [8, 4], warpsPerCTA = [4, 1], order = [1, 0]}>
#blocked1 = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [4, 8], warpsPerCTA = [4, 1], order = [1, 0]}>
#mma = #ttg.nvidia_mma<{versionMajor = 2, versionMinor = 0, warpsPerCTA = [2, 2], instrShape = [16, 8]}>
#shared = #ttg.swizzled_shared<{vec = 8, perPhase = 2, maxPhase = 4, order = [1, 0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:89", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @tiles(%arg0: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %arg1: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %arg2: !tt.ptr<f32> {tt.divisibility = 16 : i32}, %arg3: i32) attributes {noinline = false} {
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
    %10 = ttg.local_alloc : () -> !ttg.memdesc<1x32x32xf16, #shared, #smem, mutable>
    %11 = ttg.local_alloc : () -> !ttg.memdesc<1x32x32xf16, #shared, #smem, mutable>
    %c-1_i32 = arith.constant -1 : i32
    %c0_i32_3 = arith.constant 0 : i32
    %c1_i32_4 = arith.constant 1 : i32
    %12:3 = scf.for %arg4 = %c0_i32 to %arg3 step %c1_i32 iter_args(%arg5 = %cst_2, %arg6 = %c-1_i32, %arg7 = %c-1_i32) -> (tensor<32x32xf32, #mma>, i32, i32)  : i32 {
      %c1_i32_5 = arith.constant {loop.cluster = 1 : i32, loop.stage = 0 : i32} 1 : i32
      %25 = arith.addi %arg6, %c1_i32_4 {loop.cluster = 1 : i32, loop.stage = 0 : i32} : i32
      %26 = arith.cmpi sge, %25, %c1_i32_5 {loop.cluster = 1 : i32, loop.stage = 0 : i32} : i32
      %27 = arith.select %26, %c0_i32_3, %25 {loop.cluster = 1 : i32, loop.stage = 0 : i32} : i32
      %28 = arith.addi %arg7, %c1_i32_4 {loop.cluster = 0 : i32, loop.stage = 1 : i32} : i32
      %29 = arith.cmpi sge, %28, %c1_i32_5 {loop.cluster = 0 : i32, loop.stage = 1 : i32} : i32
      %30 = arith.select %29, %c0_i32_3, %28 {loop.cluster = 0 : i32, loop.stage = 1 : i32} : i32
      %31 = arith.muli %arg4, %c32_i32 {loop.cluster = 1 : i32, loop.stage = 0 : i32} : i32
      %32 = tt.splat %31 {loop.cluster = 1 : i32, loop.stage = 0 : i32} : i32 -> tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked}>>
      %33 = tt.splat %31 {loop.cluster = 1 : i32, loop.stage = 0 : i32} : i32 -> tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked}>>
      %34 = arith.addi %32, %0 {loop.cluster = 1 : i32, loop.stage = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked}>>
      %35 = arith.addi %33, %1 {loop.cluster = 1 : i32, loop.stage = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked}>>
      %36 = tt.expand_dims %34 {axis = 0 : i32, loop.cluster = 1 : i32, loop.stage = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked}>> -> tensor<1x32xi32, #blocked>
      %37 = tt.broadcast %36 {loop.cluster = 1 : i32, loop.stage = 0 : i32} : tensor<1x32xi32, #blocked> -> tensor<32x32xi32, #blocked>
      %38 = tt.addptr %6, %37 {loop.cluster = 1 : i32, loop.stage = 0 : i32} : tensor<32x32x!tt.ptr<f16>, #blocked>, tensor<32x32xi32, #blocked>
      %39 = ttg.memdesc_index %10[%27] {loop.cluster = 1 : i32, loop.stage = 0 : i32} : !ttg.memdesc<1x32x32xf16, #shared, #smem, mutable> -> !ttg.memdesc<32x32xf16, #shared, #smem, mutable>
      %40 = ttg.async_copy_global_to_local %38, %39 {contiguity = 8 : i32, loop.cluster = 1 : i32, loop.stage = 0 : i32} : tensor<32x32x!tt.ptr<f16>, #blocked> -> <32x32xf16, #shared, #smem, mutable>
      %41 = ttg.async_commit_group tokens %40 {loop.cluster = 1 : i32, loop.stage = 0 : i32}
      %42 = ttg.async_wait %41 {loop.cluster = 0 : i32, loop.stage = 1 : i32, num = 0 : i32}
      %43 = ttg.memdesc_index %10[%30] {loop.cluster = 0 : i32, loop.stage = 1 : i32} : !ttg.memdesc<1x32x32xf16, #shared, #smem, mutable> -> !ttg.memdesc<32x32xf16, #shared, #smem, mutable>
      %44 = ttg.local_load %43 token %42 {loop.cluster = 0 : i32, loop.stage = 1 : i32} : !ttg.memdesc<32x32xf16, #shared, #smem, mutable> -> tensor<32x32xf16, #blocked>
      %45 = tt.expand_dims %35 {axis = 1 : i32, loop.cluster = 1 : i32, loop.stage = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked}>> -> tensor<32x1xi32, #blocked>
      %46 = arith.muli %45, %cst_1 {loop.cluster = 1 : i32, loop.stage = 0 : i32} : tensor<32x1xi32, #blocked>
      %47 = tt.addptr %7, %46 {loop.cluster = 1 : i32, loop.stage = 0 : i32} : tensor<32x1x!tt.ptr<f16>, #blocked>, tensor<32x1xi32, #blocked>
      %48 = tt.broadcast %47 {loop.cluster = 1 : i32, loop.stage = 0 : i32} : tensor<32x1x!tt.ptr<f16>, #blocked> -> tensor<32x32x!tt.ptr<f16>, #blocked>
      %49 = tt.addptr %48, %9 {loop.cluster = 1 : i32, loop.stage = 0 : i32} : tensor<32x32x!tt.ptr<f16>, #blocked>, tensor<32x32xi32, #blocked>
      %50 = ttg.memdesc_index %11[%27] {loop.cluster = 1 : i32, loop.stage = 0 : i32} : !ttg.memdesc<1x32x32xf16, #shared, #smem, mutable> -> !ttg.memdesc<32x32xf16, #shared, #smem, mutable>
      %51 = ttg.async_copy_global_to_local %49, %50 {contiguity = 8 : i32, loop.cluster = 1 : i32, loop.stage = 0 : i32} : tensor<32x32x!tt.ptr<f16>, #blocked> -> <32x32xf16, #shared, #smem, mutable>
      %52 = ttg.async_commit_group tokens %51 {loop.cluster = 1 : i32, loop.stage = 0 : i32}
      %53 = ttg.async_wait %52 {loop.cluster = 0 : i32, loop.stage = 1 : i32, num = 0 : i32}
      %54 = ttg.memdesc_index %11[%30] {loop.cluster = 0 : i32, loop.stage = 1 : i32} : !ttg.memdesc<1x32x32xf16, #shared, #smem, mutable> -> !ttg.memdesc<32x32xf16, #shared, #smem, mutable>
      %55 = ttg.local_load %54 token %53 {loop.cluster = 0 : i32, loop.stage = 1 : i32} : !ttg.memdesc<32x32xf16, #shared, #smem, mutable> -> tensor<32x32xf16, #blocked>
      %56 = ttg.convert_layout %44 {loop.cluster = 0 : i32, loop.stage = 1 : i32} : tensor<32x32xf16, #blocked> -> tensor<32x32xf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 2}>>
      %57 = ttg.convert_layout %55 {loop.cluster = 0 : i32, loop.stage = 1 : i32} : tensor<32x32xf16, #blocked> -> tensor<32x32xf16, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 2}>>
      %58 = tt.dot %56, %57, %arg5, inputPrecision = tf32 {loop.cluster = 0 : i32, loop.stage = 1 : i32} : tensor<32x32xf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 2}>> * tensor<32x32xf16, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 2}>> -> tensor<32x32xf32, #mma>
      scf.yield %58, %27, %30 : tensor<32x32xf32, #mma>, i32, i32
    } {tt.scheduled_max_stage = 1 : i32}
    %13 = ttg.async_wait {num = 0 : i32}
    ttg.local_dealloc %11 : !ttg.memdesc<1x32x32xf16, #shared, #smem, mutable>
    ttg.local_dealloc %10 : !ttg.memdesc<1x32x32xf16, #shared, #smem, mutable>
    %14 = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked1}>>
    %15 = tt.expand_dims %14 {axis = 1 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked1}>> -> tensor<32x1xi32, #blocked1>
    %16 = arith.muli %15, %cst_0 : tensor<32x1xi32, #blocked1>
    %17 = tt.splat %arg2 : !tt.ptr<f32> -> tensor<32x1x!tt.ptr<f32>, #blocked1>
    %18 = tt.addptr %17, %16 : tensor<32x1x!tt.ptr<f32>, #blocked1>, tensor<32x1xi32, #blocked1>
    %19 = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked1}>>
    %20 = tt.expand_dims %19 {axis = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked1}>> -> tensor<1x32xi32, #blocked1>
    %21 = tt.broadcast %18 : tensor<32x1x!tt.ptr<f32>, #blocked1> -> tensor<32x32x!tt.ptr<f32>, #blocked1>
    %22 = tt.broadcast %20 : tensor<1x32xi32, #blocked1> -> tensor<32x32xi32, #blocked1>
    %23 = tt.addptr %21, %22 : tensor<32x32x!tt.ptr<f32>, #blocked1>, tensor<32x32xi32, #blocked1>
    %24 = ttg.convert_layout %12#0 : tensor<32x32xf32, #mma> -> tensor<32x32xf32, #blocked1>
    tt.store %23, %24 : tensor<32x32x!tt.ptr<f32>, #blocked1>
    tt.return
  }
}

