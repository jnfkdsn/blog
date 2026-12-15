#blocked = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [8, 4], warpsPerCTA = [4, 1], order = [1, 0]}>
#blocked1 = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [4, 8], warpsPerCTA = [4, 1], order = [1, 0]}>
#mma = #ttg.nvidia_mma<{versionMajor = 2, versionMinor = 0, warpsPerCTA = [2, 2], instrShape = [16, 8]}>
#shared = #ttg.swizzled_shared<{vec = 8, perPhase = 2, maxPhase = 4, order = [1, 0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.shared = 4096 : i32, ttg.target = "cuda:89", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @tiles(%arg0: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %arg1: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %arg2: !tt.ptr<f32> {tt.divisibility = 16 : i32}, %arg3: i32) attributes {noinline = false} {
    %cst = arith.constant dense<0.000000e+00> : tensor<32x32xf32, #mma>
    %c32_i32 = arith.constant 32 : i32
    %c1_i32 = arith.constant 1 : i32
    %c0_i32 = arith.constant 0 : i32
    %cst_0 = arith.constant dense<32> : tensor<32x1xi32, #blocked>
    %cst_1 = arith.constant dense<32> : tensor<32x1xi32, #blocked1>
    %cst_2 = arith.constant dense<256> : tensor<32x1xi32, #blocked>
    %c-1_i32 = arith.constant -1 : i32
    %0 = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked}>>
    %1 = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked}>>
    %2 = tt.expand_dims %1 {axis = 1 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked}>> -> tensor<32x1xi32, #blocked>
    %3 = arith.muli %2, %cst_2 : tensor<32x1xi32, #blocked>
    %4 = tt.splat %arg0 : !tt.ptr<f16> -> tensor<32x1x!tt.ptr<f16>, #blocked>
    %5 = tt.addptr %4, %3 : tensor<32x1x!tt.ptr<f16>, #blocked>, tensor<32x1xi32, #blocked>
    %6 = tt.broadcast %5 : tensor<32x1x!tt.ptr<f16>, #blocked> -> tensor<32x32x!tt.ptr<f16>, #blocked>
    %7 = tt.splat %arg1 : !tt.ptr<f16> -> tensor<32x1x!tt.ptr<f16>, #blocked>
    %8 = tt.expand_dims %0 {axis = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked}>> -> tensor<1x32xi32, #blocked>
    %9 = tt.broadcast %8 : tensor<1x32xi32, #blocked> -> tensor<32x32xi32, #blocked>
    %10 = ttg.local_alloc {allocation.offset = 0 : i32} : () -> !ttg.memdesc<1x32x32xf16, #shared, #smem, mutable>
    %11 = ttg.local_alloc {allocation.offset = 2048 : i32} : () -> !ttg.memdesc<1x32x32xf16, #shared, #smem, mutable>
    %12 = arith.cmpi sgt, %arg3, %c0_i32 : i32
    %13 = tt.addptr %6, %9 : tensor<32x32x!tt.ptr<f16>, #blocked>, tensor<32x32xi32, #blocked>
    %14 = ttg.memdesc_index %10[%c0_i32] : !ttg.memdesc<1x32x32xf16, #shared, #smem, mutable> -> !ttg.memdesc<32x32xf16, #shared, #smem, mutable>
    %15 = tt.splat %12 : i1 -> tensor<32x32xi1, #blocked>
    %16 = ttg.async_copy_global_to_local %13, %14 mask %15 {contiguity = 8 : i32} : tensor<32x32x!tt.ptr<f16>, #blocked> -> <32x32xf16, #shared, #smem, mutable>
    %17 = ttg.async_commit_group tokens %16
    %18 = arith.muli %2, %cst_0 : tensor<32x1xi32, #blocked>
    %19 = tt.addptr %7, %18 : tensor<32x1x!tt.ptr<f16>, #blocked>, tensor<32x1xi32, #blocked>
    %20 = tt.broadcast %19 : tensor<32x1x!tt.ptr<f16>, #blocked> -> tensor<32x32x!tt.ptr<f16>, #blocked>
    %21 = tt.addptr %20, %9 : tensor<32x32x!tt.ptr<f16>, #blocked>, tensor<32x32xi32, #blocked>
    %22 = ttg.memdesc_index %11[%c0_i32] : !ttg.memdesc<1x32x32xf16, #shared, #smem, mutable> -> !ttg.memdesc<32x32xf16, #shared, #smem, mutable>
    %23 = ttg.async_copy_global_to_local %21, %22 mask %15 {contiguity = 8 : i32} : tensor<32x32x!tt.ptr<f16>, #blocked> -> <32x32xf16, #shared, #smem, mutable>
    %24 = ttg.async_commit_group tokens %23
    %25 = ttg.async_wait %17, %24 {num = 0 : i32}
    %26 = ttg.memdesc_subslice %14[0, 0] : !ttg.memdesc<32x32xf16, #shared, #smem, mutable> -> !ttg.memdesc<32x16xf16, #shared, #smem, mutable, 32x32>
    %27 = ttg.local_load %26 token %25 : !ttg.memdesc<32x16xf16, #shared, #smem, mutable, 32x32> -> tensor<32x16xf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 2}>>
    %28 = ttg.memdesc_subslice %22[0, 0] : !ttg.memdesc<32x32xf16, #shared, #smem, mutable> -> !ttg.memdesc<16x32xf16, #shared, #smem, mutable, 32x32>
    %29 = ttg.local_load %28 token %25 : !ttg.memdesc<16x32xf16, #shared, #smem, mutable, 32x32> -> tensor<16x32xf16, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 2}>>
    %30:10 = scf.for %arg4 = %c0_i32 to %arg3 step %c1_i32 iter_args(%arg5 = %cst, %arg6 = %c-1_i32, %arg7 = %17, %arg8 = %24, %arg9 = %14, %arg10 = %22, %arg11 = %25, %arg12 = %25, %arg13 = %27, %arg14 = %29) -> (tensor<32x32xf32, #mma>, i32, !ttg.async.token, !ttg.async.token, !ttg.memdesc<32x32xf16, #shared, #smem, mutable>, !ttg.memdesc<32x32xf16, #shared, #smem, mutable>, !ttg.async.token, !ttg.async.token, tensor<32x16xf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 2}>>, tensor<16x32xf16, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 2}>>)  : i32 {
      %43 = arith.subi %arg3, %c1_i32 : i32
      %44 = arith.cmpi slt, %arg4, %43 : i32
      %45 = arith.addi %arg6, %c1_i32 : i32
      %46 = arith.cmpi sge, %45, %c1_i32 : i32
      %47 = arith.select %46, %c0_i32, %45 : i32
      %48 = ttg.async_wait %arg7, %arg8 {num = 0 : i32}
      %49 = ttg.memdesc_subslice %arg9[0, 16] : !ttg.memdesc<32x32xf16, #shared, #smem, mutable> -> !ttg.memdesc<32x16xf16, #shared, #smem, mutable, 32x32>
      %50 = ttg.local_load %49 token %arg11 : !ttg.memdesc<32x16xf16, #shared, #smem, mutable, 32x32> -> tensor<32x16xf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 2}>>
      %51 = ttg.memdesc_subslice %arg10[16, 0] : !ttg.memdesc<32x32xf16, #shared, #smem, mutable> -> !ttg.memdesc<16x32xf16, #shared, #smem, mutable, 32x32>
      %52 = ttg.local_load %51 token %arg12 : !ttg.memdesc<16x32xf16, #shared, #smem, mutable, 32x32> -> tensor<16x32xf16, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 2}>>
      %53 = tt.dot %arg13, %arg14, %arg5, inputPrecision = tf32 : tensor<32x16xf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 2}>> * tensor<16x32xf16, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 2}>> -> tensor<32x32xf32, #mma>
      %54 = arith.addi %arg4, %c1_i32 : i32
      %55 = arith.muli %54, %c32_i32 : i32
      %56 = tt.splat %55 : i32 -> tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked}>>
      %57 = tt.splat %55 : i32 -> tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked}>>
      %58 = arith.addi %56, %0 : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked}>>
      %59 = arith.addi %57, %1 : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked}>>
      %60 = tt.expand_dims %58 {axis = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked}>> -> tensor<1x32xi32, #blocked>
      %61 = tt.broadcast %60 : tensor<1x32xi32, #blocked> -> tensor<32x32xi32, #blocked>
      %62 = tt.addptr %6, %61 : tensor<32x32x!tt.ptr<f16>, #blocked>, tensor<32x32xi32, #blocked>
      %63 = tt.splat %44 : i1 -> tensor<32x32xi1, #blocked>
      %64 = ttg.async_copy_global_to_local %62, %14 mask %63 {contiguity = 8 : i32} : tensor<32x32x!tt.ptr<f16>, #blocked> -> <32x32xf16, #shared, #smem, mutable>
      %65 = ttg.async_commit_group tokens %64
      %66 = tt.expand_dims %59 {axis = 1 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked}>> -> tensor<32x1xi32, #blocked>
      %67 = arith.muli %66, %cst_0 : tensor<32x1xi32, #blocked>
      %68 = tt.addptr %7, %67 : tensor<32x1x!tt.ptr<f16>, #blocked>, tensor<32x1xi32, #blocked>
      %69 = tt.broadcast %68 : tensor<32x1x!tt.ptr<f16>, #blocked> -> tensor<32x32x!tt.ptr<f16>, #blocked>
      %70 = tt.addptr %69, %9 : tensor<32x32x!tt.ptr<f16>, #blocked>, tensor<32x32xi32, #blocked>
      %71 = ttg.async_copy_global_to_local %70, %22 mask %63 {contiguity = 8 : i32} : tensor<32x32x!tt.ptr<f16>, #blocked> -> <32x32xf16, #shared, #smem, mutable>
      %72 = ttg.async_commit_group tokens %71
      %73 = arith.addi %47, %c1_i32 : i32
      %74 = arith.cmpi sge, %73, %c1_i32 : i32
      %75 = arith.select %74, %c0_i32, %73 : i32
      %76 = ttg.memdesc_index %10[%75] : !ttg.memdesc<1x32x32xf16, #shared, #smem, mutable> -> !ttg.memdesc<32x32xf16, #shared, #smem, mutable>
      %77 = ttg.memdesc_index %11[%75] : !ttg.memdesc<1x32x32xf16, #shared, #smem, mutable> -> !ttg.memdesc<32x32xf16, #shared, #smem, mutable>
      %78 = ttg.async_wait %65, %72 {num = 0 : i32}
      %79 = ttg.async_wait %65, %72 {num = 0 : i32}
      %80 = ttg.memdesc_subslice %76[0, 0] : !ttg.memdesc<32x32xf16, #shared, #smem, mutable> -> !ttg.memdesc<32x16xf16, #shared, #smem, mutable, 32x32>
      %81 = ttg.local_load %80 token %78 : !ttg.memdesc<32x16xf16, #shared, #smem, mutable, 32x32> -> tensor<32x16xf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 2}>>
      %82 = ttg.memdesc_subslice %77[0, 0] : !ttg.memdesc<32x32xf16, #shared, #smem, mutable> -> !ttg.memdesc<16x32xf16, #shared, #smem, mutable, 32x32>
      %83 = ttg.local_load %82 token %79 : !ttg.memdesc<16x32xf16, #shared, #smem, mutable, 32x32> -> tensor<16x32xf16, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 2}>>
      %84 = tt.dot %50, %52, %53, inputPrecision = tf32 : tensor<32x16xf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 2}>> * tensor<16x32xf16, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 2}>> -> tensor<32x32xf32, #mma>
      scf.yield %84, %47, %65, %72, %76, %77, %78, %79, %81, %83 : tensor<32x32xf32, #mma>, i32, !ttg.async.token, !ttg.async.token, !ttg.memdesc<32x32xf16, #shared, #smem, mutable>, !ttg.memdesc<32x32xf16, #shared, #smem, mutable>, !ttg.async.token, !ttg.async.token, tensor<32x16xf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 2}>>, tensor<16x32xf16, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 2}>>
    }
    %31 = ttg.async_wait {num = 0 : i32}
    ttg.local_dealloc %11 : !ttg.memdesc<1x32x32xf16, #shared, #smem, mutable>
    ttg.local_dealloc %10 : !ttg.memdesc<1x32x32xf16, #shared, #smem, mutable>
    %32 = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked1}>>
    %33 = tt.expand_dims %32 {axis = 1 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked1}>> -> tensor<32x1xi32, #blocked1>
    %34 = arith.muli %33, %cst_1 : tensor<32x1xi32, #blocked1>
    %35 = tt.splat %arg2 : !tt.ptr<f32> -> tensor<32x1x!tt.ptr<f32>, #blocked1>
    %36 = tt.addptr %35, %34 : tensor<32x1x!tt.ptr<f32>, #blocked1>, tensor<32x1xi32, #blocked1>
    %37 = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked1}>>
    %38 = tt.expand_dims %37 {axis = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked1}>> -> tensor<1x32xi32, #blocked1>
    %39 = tt.broadcast %36 : tensor<32x1x!tt.ptr<f32>, #blocked1> -> tensor<32x32x!tt.ptr<f32>, #blocked1>
    %40 = tt.broadcast %38 : tensor<1x32xi32, #blocked1> -> tensor<32x32xi32, #blocked1>
    %41 = tt.addptr %39, %40 : tensor<32x32x!tt.ptr<f32>, #blocked1>, tensor<32x32xi32, #blocked1>
    %42 = ttg.convert_layout %30#0 {allocation.offset = 0 : i32} : tensor<32x32xf32, #mma> -> tensor<32x32xf32, #blocked1>
    tt.store %41, %42 : tensor<32x32x!tt.ptr<f32>, #blocked1>
    tt.return
  }
}

