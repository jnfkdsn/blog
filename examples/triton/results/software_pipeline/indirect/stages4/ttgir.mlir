#blocked = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [8, 4], warpsPerCTA = [4, 1], order = [1, 0]}>
#blocked1 = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [4, 8], warpsPerCTA = [4, 1], order = [1, 0]}>
#blocked2 = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
#mma = #ttg.nvidia_mma<{versionMajor = 2, versionMinor = 0, warpsPerCTA = [2, 2], instrShape = [16, 8]}>
#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#shared1 = #ttg.swizzled_shared<{vec = 8, perPhase = 2, maxPhase = 4, order = [1, 0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:89", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @gather_tiles(%arg0: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %arg1: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %arg2: !tt.ptr<i32> {tt.divisibility = 16 : i32}, %arg3: !tt.ptr<f32> {tt.divisibility = 16 : i32}, %arg4: i32) attributes {noinline = false} {
    %cst = arith.constant dense<0.000000e+00> : tensor<32x32xf32, #mma>
    %c32_i32 = arith.constant 32 : i32
    %c1_i32 = arith.constant 1 : i32
    %c0_i32 = arith.constant 0 : i32
    %cst_0 = arith.constant dense<32> : tensor<32x1xi32, #blocked>
    %cst_1 = arith.constant dense<32> : tensor<32x1xi32, #blocked1>
    %cst_2 = arith.constant dense<256> : tensor<32x1xi32, #blocked>
    %c2_i32 = arith.constant 2 : i32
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
    %36 = arith.muli %35, %cst_0 : tensor<32x1xi32, #blocked>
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
    %48 = ttg.async_wait %34, %42, %47 {num = 0 : i32}
    %49 = ttg.memdesc_subslice %31[0, 0] : !ttg.memdesc<32x32xf16, #shared1, #smem, mutable> -> !ttg.memdesc<32x16xf16, #shared1, #smem, mutable, 32x32>
    %50 = ttg.local_load %49 token %48 : !ttg.memdesc<32x16xf16, #shared1, #smem, mutable, 32x32> -> tensor<32x16xf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 2}>>
    %51 = ttg.memdesc_subslice %40[0, 0] : !ttg.memdesc<32x32xf16, #shared1, #smem, mutable> -> !ttg.memdesc<16x32xf16, #shared1, #smem, mutable, 32x32>
    %52 = ttg.local_load %51 token %48 : !ttg.memdesc<16x32xf16, #shared1, #smem, mutable, 32x32> -> tensor<16x32xf16, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 2}>>
    %53:8 = scf.for %arg5 = %c0_i32 to %arg4 step %c1_i32 iter_args(%arg6 = %cst, %arg7 = %34, %arg8 = %42, %arg9 = %47, %arg10 = %48, %arg11 = %48, %arg12 = %50, %arg13 = %52) -> (tensor<32x32xf32, #mma>, !ttg.async.token, !ttg.async.token, !ttg.async.token, !ttg.async.token, !ttg.async.token, tensor<32x16xf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 2}>>, tensor<16x32xf16, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 2}>>)  : i32 {
      %66 = arith.subi %arg4, %c2_i32 : i32
      %67 = arith.cmpi slt, %arg5, %66 : i32
      %68 = arith.subi %arg4, %c1_i32 : i32
      %69 = arith.cmpi slt, %arg5, %68 : i32
      %70 = ttg.async_wait %arg7, %arg8, %arg9 {num = 0 : i32}
      %71 = ttg.memdesc_subslice %31[0, 16] : !ttg.memdesc<32x32xf16, #shared1, #smem, mutable> -> !ttg.memdesc<32x16xf16, #shared1, #smem, mutable, 32x32>
      %72 = ttg.local_load %71 token %arg10 : !ttg.memdesc<32x16xf16, #shared1, #smem, mutable, 32x32> -> tensor<32x16xf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 2}>>
      %73 = ttg.memdesc_subslice %40[16, 0] : !ttg.memdesc<32x32xf16, #shared1, #smem, mutable> -> !ttg.memdesc<16x32xf16, #shared1, #smem, mutable, 32x32>
      %74 = ttg.local_load %73 token %arg11 : !ttg.memdesc<16x32xf16, #shared1, #smem, mutable, 32x32> -> tensor<16x32xf16, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 2}>>
      %75 = tt.dot %arg12, %arg13, %arg6, inputPrecision = tf32 : tensor<32x16xf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 2}>> * tensor<16x32xf16, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 2}>> -> tensor<32x32xf32, #mma>
      %76 = ttg.local_load %15 token %70 : !ttg.memdesc<1xi32, #shared, #smem, mutable> -> tensor<1xi32, #blocked2>
      %77 = tt.unsplat %76 : tensor<1xi32, #blocked2>
      %78 = arith.muli %77, %c32_i32 : i32
      %79 = tt.splat %78 : i32 -> tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked}>>
      %80 = tt.splat %78 : i32 -> tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked}>>
      %81 = arith.addi %79, %0 : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked}>>
      %82 = arith.addi %80, %1 : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked}>>
      %83 = tt.expand_dims %81 {axis = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked}>> -> tensor<1x32xi32, #blocked>
      %84 = tt.broadcast %83 : tensor<1x32xi32, #blocked> -> tensor<32x32xi32, #blocked>
      %85 = tt.addptr %6, %84 : tensor<32x32x!tt.ptr<f16>, #blocked>, tensor<32x32xi32, #blocked>
      %86 = tt.splat %69 : i1 -> tensor<32x32xi1, #blocked>
      %87 = ttg.async_copy_global_to_local %85, %31 mask %86 {contiguity = 8 : i32} : tensor<32x32x!tt.ptr<f16>, #blocked> -> <32x32xf16, #shared1, #smem, mutable>
      %88 = ttg.async_commit_group tokens %87
      %89 = tt.expand_dims %82 {axis = 1 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked}>> -> tensor<32x1xi32, #blocked>
      %90 = arith.muli %89, %cst_0 : tensor<32x1xi32, #blocked>
      %91 = tt.addptr %7, %90 : tensor<32x1x!tt.ptr<f16>, #blocked>, tensor<32x1xi32, #blocked>
      %92 = tt.broadcast %91 : tensor<32x1x!tt.ptr<f16>, #blocked> -> tensor<32x32x!tt.ptr<f16>, #blocked>
      %93 = tt.addptr %92, %9 : tensor<32x32x!tt.ptr<f16>, #blocked>, tensor<32x32xi32, #blocked>
      %94 = ttg.async_copy_global_to_local %93, %40 mask %86 {contiguity = 8 : i32} : tensor<32x32x!tt.ptr<f16>, #blocked> -> <32x32xf16, #shared1, #smem, mutable>
      %95 = ttg.async_commit_group tokens %94
      %96 = arith.addi %arg5, %c2_i32 : i32
      %97 = tt.addptr %arg2, %96 : !tt.ptr<i32>, i32
      %98 = tt.splat %97 : !tt.ptr<i32> -> tensor<1x!tt.ptr<i32>, #blocked2>
      %99 = tt.splat %67 : i1 -> tensor<1xi1, #blocked2>
      %100 = ttg.async_copy_global_to_local %98, %15 mask %99 : tensor<1x!tt.ptr<i32>, #blocked2> -> <1xi32, #shared, #smem, mutable>
      %101 = ttg.async_commit_group tokens %100
      %102 = ttg.async_wait %88, %95, %101 {num = 0 : i32}
      %103 = ttg.async_wait %88, %95, %101 {num = 0 : i32}
      %104 = ttg.local_load %49 token %102 : !ttg.memdesc<32x16xf16, #shared1, #smem, mutable, 32x32> -> tensor<32x16xf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 2}>>
      %105 = ttg.local_load %51 token %103 : !ttg.memdesc<16x32xf16, #shared1, #smem, mutable, 32x32> -> tensor<16x32xf16, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 2}>>
      %106 = tt.dot %72, %74, %75, inputPrecision = tf32 : tensor<32x16xf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 2}>> * tensor<16x32xf16, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 2}>> -> tensor<32x32xf32, #mma>
      scf.yield %106, %88, %95, %101, %102, %103, %104, %105 : tensor<32x32xf32, #mma>, !ttg.async.token, !ttg.async.token, !ttg.async.token, !ttg.async.token, !ttg.async.token, tensor<32x16xf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 2}>>, tensor<16x32xf16, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 2}>>
    }
    %54 = ttg.async_wait {num = 0 : i32}
    ttg.local_dealloc %12 : !ttg.memdesc<1x32x32xf16, #shared1, #smem, mutable>
    ttg.local_dealloc %11 : !ttg.memdesc<1x32x32xf16, #shared1, #smem, mutable>
    ttg.local_dealloc %10 : !ttg.memdesc<1x1xi32, #shared, #smem, mutable>
    %55 = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked1}>>
    %56 = tt.expand_dims %55 {axis = 1 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked1}>> -> tensor<32x1xi32, #blocked1>
    %57 = arith.muli %56, %cst_1 : tensor<32x1xi32, #blocked1>
    %58 = tt.splat %arg3 : !tt.ptr<f32> -> tensor<32x1x!tt.ptr<f32>, #blocked1>
    %59 = tt.addptr %58, %57 : tensor<32x1x!tt.ptr<f32>, #blocked1>, tensor<32x1xi32, #blocked1>
    %60 = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked1}>>
    %61 = tt.expand_dims %60 {axis = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked1}>> -> tensor<1x32xi32, #blocked1>
    %62 = tt.broadcast %59 : tensor<32x1x!tt.ptr<f32>, #blocked1> -> tensor<32x32x!tt.ptr<f32>, #blocked1>
    %63 = tt.broadcast %61 : tensor<1x32xi32, #blocked1> -> tensor<32x32xi32, #blocked1>
    %64 = tt.addptr %62, %63 : tensor<32x32x!tt.ptr<f32>, #blocked1>, tensor<32x32xi32, #blocked1>
    %65 = ttg.convert_layout %53#0 : tensor<32x32xf32, #mma> -> tensor<32x32xf32, #blocked1>
    tt.store %64, %65 : tensor<32x32x!tt.ptr<f32>, #blocked1>
    tt.return
  }
}
