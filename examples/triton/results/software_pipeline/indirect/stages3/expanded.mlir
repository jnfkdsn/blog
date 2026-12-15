#blocked = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [8, 4], warpsPerCTA = [4, 1], order = [1, 0]}>
#blocked1 = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [4, 8], warpsPerCTA = [4, 1], order = [1, 0]}>
#blocked2 = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
#mma = #ttg.nvidia_mma<{versionMajor = 2, versionMinor = 0, warpsPerCTA = [2, 2], instrShape = [16, 8]}>
#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#shared1 = #ttg.swizzled_shared<{vec = 8, perPhase = 2, maxPhase = 4, order = [1, 0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:89", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @gather_tiles(%arg0: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %arg1: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %arg2: !tt.ptr<i32> {tt.divisibility = 16 : i32}, %arg3: !tt.ptr<f32> {tt.divisibility = 16 : i32}, %arg4: i32) attributes {noinline = false} {
    %c2_i32 = arith.constant 2 : i32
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
    %13 = arith.cmpi sgt, %arg4, %c0_i32 : i32
    %14 = tt.splat %arg2 : !tt.ptr<i32> -> tensor<1x!tt.ptr<i32>, #blocked2>
    %15 = ttg.memdesc_index %10[%c0_i32] : !ttg.memdesc<1x1xi32, #shared, #smem, mutable> -> !ttg.memdesc<1xi32, #shared, #smem, mutable>
    %16 = tt.splat %13 : i1 -> tensor<1xi1, #blocked2>
    %17 = ttg.async_copy_global_to_local %14, %15 mask %16 : tensor<1x!tt.ptr<i32>, #blocked2> -> <1xi32, #shared, #smem, mutable>
    %18 = ttg.async_commit_group tokens %17
    %19 = arith.cmpi sgt, %arg4, %c1_i32 : i32
    %20 = ttg.async_wait %18 {num = 0 : i32}
    %21 = ttg.local_load %15 token %20 : !ttg.memdesc<1xi32, #shared, #smem, mutable> -> tensor<1xi32, #blocked2>
    %22 = tt.unsplat %21 : tensor<1xi32, #blocked2>
    %23 = arith.muli %22, %c32_i32 : i32
    %24 = tt.splat %23 : i32 -> tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked}>>
    %25 = tt.splat %23 : i32 -> tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked}>>
    %26 = arith.addi %24, %0 : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked}>>
    %27 = arith.addi %25, %1 : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked}>>
    %28 = tt.expand_dims %26 {axis = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked}>> -> tensor<1x32xi32, #blocked>
    %29 = tt.broadcast %28 : tensor<1x32xi32, #blocked> -> tensor<32x32xi32, #blocked>
    %30 = tt.addptr %6, %29 : tensor<32x32x!tt.ptr<f16>, #blocked>, tensor<32x32xi32, #blocked>
    %31 = ttg.memdesc_index %11[%c0_i32] : !ttg.memdesc<1x32x32xf16, #shared1, #smem, mutable> -> !ttg.memdesc<32x32xf16, #shared1, #smem, mutable>
    %32 = tt.splat %13 : i1 -> tensor<32x32xi1, #blocked>
    %33 = ttg.async_copy_global_to_local %30, %31 mask %32 {contiguity = 8 : i32} : tensor<32x32x!tt.ptr<f16>, #blocked> -> <32x32xf16, #shared1, #smem, mutable>
    %34 = ttg.async_commit_group tokens %33
    %35 = tt.expand_dims %27 {axis = 1 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked}>> -> tensor<32x1xi32, #blocked>
    %36 = arith.muli %35, %cst_1 : tensor<32x1xi32, #blocked>
    %37 = tt.addptr %7, %36 : tensor<32x1x!tt.ptr<f16>, #blocked>, tensor<32x1xi32, #blocked>
    %38 = tt.broadcast %37 : tensor<32x1x!tt.ptr<f16>, #blocked> -> tensor<32x32x!tt.ptr<f16>, #blocked>
    %39 = tt.addptr %38, %9 : tensor<32x32x!tt.ptr<f16>, #blocked>, tensor<32x32xi32, #blocked>
    %40 = ttg.memdesc_index %12[%c0_i32] : !ttg.memdesc<1x32x32xf16, #shared1, #smem, mutable> -> !ttg.memdesc<32x32xf16, #shared1, #smem, mutable>
    %41 = ttg.async_copy_global_to_local %39, %40 mask %32 {contiguity = 8 : i32} : tensor<32x32x!tt.ptr<f16>, #blocked> -> <32x32xf16, #shared1, #smem, mutable>
    %42 = ttg.async_commit_group tokens %41
    %43 = tt.addptr %arg2, %c1_i32 : !tt.ptr<i32>, i32
    %44 = tt.splat %43 : !tt.ptr<i32> -> tensor<1x!tt.ptr<i32>, #blocked2>
    %45 = tt.splat %19 : i1 -> tensor<1xi1, #blocked2>
    %46 = ttg.async_copy_global_to_local %44, %15 mask %45 : tensor<1x!tt.ptr<i32>, #blocked2> -> <1xi32, #shared, #smem, mutable>
    %47 = ttg.async_commit_group tokens %46
    %48:6 = scf.for %arg5 = %c0_i32 to %arg4 step %c1_i32 iter_args(%arg6 = %cst_2, %arg7 = %c0_i32, %arg8 = %c0_i32, %arg9 = %34, %arg10 = %42, %arg11 = %47) -> (tensor<32x32xf32, #mma>, i32, i32, !ttg.async.token, !ttg.async.token, !ttg.async.token)  : i32 {
      %61 = arith.subi %arg4, %c2_i32 : i32
      %62 = arith.cmpi slt, %arg5, %61 : i32
      %63 = arith.subi %arg4, %c1_i32 : i32
      %64 = arith.cmpi slt, %arg5, %63 : i32
      %65 = ttg.async_wait %arg9, %arg10, %arg11 {num = 0 : i32}
      %66 = ttg.memdesc_index %11[%arg8] : !ttg.memdesc<1x32x32xf16, #shared1, #smem, mutable> -> !ttg.memdesc<32x32xf16, #shared1, #smem, mutable>
      %67 = ttg.local_load %66 token %65 : !ttg.memdesc<32x32xf16, #shared1, #smem, mutable> -> tensor<32x32xf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 2}>>
      %68 = ttg.memdesc_index %12[%arg8] : !ttg.memdesc<1x32x32xf16, #shared1, #smem, mutable> -> !ttg.memdesc<32x32xf16, #shared1, #smem, mutable>
      %69 = ttg.local_load %68 token %65 : !ttg.memdesc<32x32xf16, #shared1, #smem, mutable> -> tensor<32x32xf16, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 2}>>
      %70 = tt.dot %67, %69, %arg6, inputPrecision = tf32 : tensor<32x32xf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 2}>> * tensor<32x32xf16, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 2}>> -> tensor<32x32xf32, #mma>
      %71 = arith.addi %arg8, %c1_i32 : i32
      %72 = arith.cmpi sge, %71, %c1_i32 : i32
      %73 = arith.select %72, %c0_i32, %71 : i32
      %74 = ttg.memdesc_index %10[%73] : !ttg.memdesc<1x1xi32, #shared, #smem, mutable> -> !ttg.memdesc<1xi32, #shared, #smem, mutable>
      %75 = ttg.local_load %74 token %65 : !ttg.memdesc<1xi32, #shared, #smem, mutable> -> tensor<1xi32, #blocked2>
      %76 = tt.unsplat %75 : tensor<1xi32, #blocked2>
      %77 = arith.muli %76, %c32_i32 : i32
      %78 = tt.splat %77 : i32 -> tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked}>>
      %79 = tt.splat %77 : i32 -> tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked}>>
      %80 = arith.addi %78, %0 : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked}>>
      %81 = arith.addi %79, %1 : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked}>>
      %82 = tt.expand_dims %80 {axis = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked}>> -> tensor<1x32xi32, #blocked>
      %83 = tt.broadcast %82 : tensor<1x32xi32, #blocked> -> tensor<32x32xi32, #blocked>
      %84 = tt.addptr %6, %83 : tensor<32x32x!tt.ptr<f16>, #blocked>, tensor<32x32xi32, #blocked>
      %85 = ttg.memdesc_index %11[%arg7] : !ttg.memdesc<1x32x32xf16, #shared1, #smem, mutable> -> !ttg.memdesc<32x32xf16, #shared1, #smem, mutable>
      %86 = tt.splat %64 : i1 -> tensor<32x32xi1, #blocked>
      %87 = ttg.async_copy_global_to_local %84, %85 mask %86 {contiguity = 8 : i32} : tensor<32x32x!tt.ptr<f16>, #blocked> -> <32x32xf16, #shared1, #smem, mutable>
      %88 = ttg.async_commit_group tokens %87
      %89 = tt.expand_dims %81 {axis = 1 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked}>> -> tensor<32x1xi32, #blocked>
      %90 = arith.muli %89, %cst_1 : tensor<32x1xi32, #blocked>
      %91 = tt.addptr %7, %90 : tensor<32x1x!tt.ptr<f16>, #blocked>, tensor<32x1xi32, #blocked>
      %92 = tt.broadcast %91 : tensor<32x1x!tt.ptr<f16>, #blocked> -> tensor<32x32x!tt.ptr<f16>, #blocked>
      %93 = tt.addptr %92, %9 : tensor<32x32x!tt.ptr<f16>, #blocked>, tensor<32x32xi32, #blocked>
      %94 = ttg.memdesc_index %12[%arg7] : !ttg.memdesc<1x32x32xf16, #shared1, #smem, mutable> -> !ttg.memdesc<32x32xf16, #shared1, #smem, mutable>
      %95 = ttg.async_copy_global_to_local %93, %94 mask %86 {contiguity = 8 : i32} : tensor<32x32x!tt.ptr<f16>, #blocked> -> <32x32xf16, #shared1, #smem, mutable>
      %96 = ttg.async_commit_group tokens %95
      %97 = arith.addi %arg7, %c1_i32 : i32
      %98 = arith.cmpi sge, %97, %c1_i32 : i32
      %99 = arith.select %98, %c0_i32, %97 : i32
      %100 = arith.addi %arg5, %c2_i32 : i32
      %101 = tt.addptr %arg2, %100 : !tt.ptr<i32>, i32
      %102 = tt.splat %101 : !tt.ptr<i32> -> tensor<1x!tt.ptr<i32>, #blocked2>
      %103 = ttg.memdesc_index %10[%99] : !ttg.memdesc<1x1xi32, #shared, #smem, mutable> -> !ttg.memdesc<1xi32, #shared, #smem, mutable>
      %104 = tt.splat %62 : i1 -> tensor<1xi1, #blocked2>
      %105 = ttg.async_copy_global_to_local %102, %103 mask %104 : tensor<1x!tt.ptr<i32>, #blocked2> -> <1xi32, #shared, #smem, mutable>
      %106 = ttg.async_commit_group tokens %105
      scf.yield %70, %99, %73, %88, %96, %106 : tensor<32x32xf32, #mma>, i32, i32, !ttg.async.token, !ttg.async.token, !ttg.async.token
    }
    %49 = ttg.async_wait {num = 0 : i32}
    ttg.local_dealloc %12 : !ttg.memdesc<1x32x32xf16, #shared1, #smem, mutable>
    ttg.local_dealloc %11 : !ttg.memdesc<1x32x32xf16, #shared1, #smem, mutable>
    ttg.local_dealloc %10 : !ttg.memdesc<1x1xi32, #shared, #smem, mutable>
    %50 = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked1}>>
    %51 = tt.expand_dims %50 {axis = 1 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked1}>> -> tensor<32x1xi32, #blocked1>
    %52 = arith.muli %51, %cst_0 : tensor<32x1xi32, #blocked1>
    %53 = tt.splat %arg3 : !tt.ptr<f32> -> tensor<32x1x!tt.ptr<f32>, #blocked1>
    %54 = tt.addptr %53, %52 : tensor<32x1x!tt.ptr<f32>, #blocked1>, tensor<32x1xi32, #blocked1>
    %55 = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked1}>>
    %56 = tt.expand_dims %55 {axis = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked1}>> -> tensor<1x32xi32, #blocked1>
    %57 = tt.broadcast %54 : tensor<32x1x!tt.ptr<f32>, #blocked1> -> tensor<32x32x!tt.ptr<f32>, #blocked1>
    %58 = tt.broadcast %56 : tensor<1x32xi32, #blocked1> -> tensor<32x32xi32, #blocked1>
    %59 = tt.addptr %57, %58 : tensor<32x32x!tt.ptr<f32>, #blocked1>, tensor<32x32xi32, #blocked1>
    %60 = ttg.convert_layout %48#0 : tensor<32x32xf32, #mma> -> tensor<32x32xf32, #blocked1>
    tt.store %59, %60 : tensor<32x32x!tt.ptr<f32>, #blocked1>
    tt.return
  }
}

