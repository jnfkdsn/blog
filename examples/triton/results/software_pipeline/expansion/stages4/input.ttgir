#blocked = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [8, 4], warpsPerCTA = [4, 1], order = [1, 0]}>
#blocked1 = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [4, 8], warpsPerCTA = [4, 1], order = [1, 0]}>
#mma = #ttg.nvidia_mma<{versionMajor = 2, versionMinor = 0, warpsPerCTA = [2, 2], instrShape = [16, 8]}>
#shared = #ttg.swizzled_shared<{vec = 8, perPhase = 2, maxPhase = 4, order = [1, 0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:89", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @tiles(%arg0: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %arg1: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %arg2: !tt.ptr<f32> {tt.divisibility = 16 : i32}, %arg3: i32) attributes {noinline = false} {
    %cst = arith.constant dense<64> : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked}>>
    %cst_0 = arith.constant dense<64> : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked}>>
    %cst_1 = arith.constant dense<32> : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked}>>
    %cst_2 = arith.constant dense<32> : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked}>>
    %c2_i32 = arith.constant 2 : i32
    %c3_i32 = arith.constant 3 : i32
    %c-1_i32 = arith.constant -1 : i32
    %cst_3 = arith.constant dense<256> : tensor<32x1xi32, #blocked>
    %cst_4 = arith.constant dense<32> : tensor<32x1xi32, #blocked1>
    %cst_5 = arith.constant dense<32> : tensor<32x1xi32, #blocked>
    %c0_i32 = arith.constant 0 : i32
    %c1_i32 = arith.constant 1 : i32
    %c32_i32 = arith.constant 32 : i32
    %cst_6 = arith.constant dense<0.000000e+00> : tensor<32x32xf32, #mma>
    %0 = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked}>>
    %1 = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked}>>
    %2 = tt.expand_dims %1 {axis = 1 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked}>> -> tensor<32x1xi32, #blocked>
    %3 = arith.muli %2, %cst_3 : tensor<32x1xi32, #blocked>
    %4 = tt.splat %arg0 : !tt.ptr<f16> -> tensor<32x1x!tt.ptr<f16>, #blocked>
    %5 = tt.addptr %4, %3 : tensor<32x1x!tt.ptr<f16>, #blocked>, tensor<32x1xi32, #blocked>
    %6 = tt.broadcast %5 : tensor<32x1x!tt.ptr<f16>, #blocked> -> tensor<32x32x!tt.ptr<f16>, #blocked>
    %7 = tt.splat %arg1 : !tt.ptr<f16> -> tensor<32x1x!tt.ptr<f16>, #blocked>
    %8 = tt.expand_dims %0 {axis = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked}>> -> tensor<1x32xi32, #blocked>
    %9 = tt.broadcast %8 : tensor<1x32xi32, #blocked> -> tensor<32x32xi32, #blocked>
    %10 = ttg.local_alloc : () -> !ttg.memdesc<3x32x32xf16, #shared, #smem, mutable>
    %11 = ttg.local_alloc : () -> !ttg.memdesc<3x32x32xf16, #shared, #smem, mutable>
    %12 = arith.cmpi sgt, %arg3, %c0_i32 : i32
    %13 = tt.addptr %6, %9 : tensor<32x32x!tt.ptr<f16>, #blocked>, tensor<32x32xi32, #blocked>
    %14 = ttg.memdesc_index %10[%c0_i32] : !ttg.memdesc<3x32x32xf16, #shared, #smem, mutable> -> !ttg.memdesc<32x32xf16, #shared, #smem, mutable>
    %15 = tt.splat %12 : i1 -> tensor<32x32xi1, #blocked>
    %16 = ttg.async_copy_global_to_local %13, %14 mask %15 {contiguity = 8 : i32} : tensor<32x32x!tt.ptr<f16>, #blocked> -> <32x32xf16, #shared, #smem, mutable>
    %17 = ttg.async_commit_group tokens %16
    %18 = arith.muli %2, %cst_5 : tensor<32x1xi32, #blocked>
    %19 = tt.addptr %7, %18 : tensor<32x1x!tt.ptr<f16>, #blocked>, tensor<32x1xi32, #blocked>
    %20 = tt.broadcast %19 : tensor<32x1x!tt.ptr<f16>, #blocked> -> tensor<32x32x!tt.ptr<f16>, #blocked>
    %21 = tt.addptr %20, %9 : tensor<32x32x!tt.ptr<f16>, #blocked>, tensor<32x32xi32, #blocked>
    %22 = ttg.memdesc_index %11[%c0_i32] : !ttg.memdesc<3x32x32xf16, #shared, #smem, mutable> -> !ttg.memdesc<32x32xf16, #shared, #smem, mutable>
    %23 = ttg.async_copy_global_to_local %21, %22 mask %15 {contiguity = 8 : i32} : tensor<32x32x!tt.ptr<f16>, #blocked> -> <32x32xf16, #shared, #smem, mutable>
    %24 = ttg.async_commit_group tokens %23
    %25 = arith.cmpi sgt, %arg3, %c1_i32 : i32
    %26 = arith.addi %0, %cst_2 : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked}>>
    %27 = arith.addi %1, %cst_1 : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked}>>
    %28 = tt.expand_dims %26 {axis = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked}>> -> tensor<1x32xi32, #blocked>
    %29 = tt.broadcast %28 : tensor<1x32xi32, #blocked> -> tensor<32x32xi32, #blocked>
    %30 = tt.addptr %6, %29 : tensor<32x32x!tt.ptr<f16>, #blocked>, tensor<32x32xi32, #blocked>
    %31 = ttg.memdesc_index %10[%c1_i32] : !ttg.memdesc<3x32x32xf16, #shared, #smem, mutable> -> !ttg.memdesc<32x32xf16, #shared, #smem, mutable>
    %32 = tt.splat %25 : i1 -> tensor<32x32xi1, #blocked>
    %33 = ttg.async_copy_global_to_local %30, %31 mask %32 {contiguity = 8 : i32} : tensor<32x32x!tt.ptr<f16>, #blocked> -> <32x32xf16, #shared, #smem, mutable>
    %34 = ttg.async_commit_group tokens %33
    %35 = tt.expand_dims %27 {axis = 1 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked}>> -> tensor<32x1xi32, #blocked>
    %36 = arith.muli %35, %cst_5 : tensor<32x1xi32, #blocked>
    %37 = tt.addptr %7, %36 : tensor<32x1x!tt.ptr<f16>, #blocked>, tensor<32x1xi32, #blocked>
    %38 = tt.broadcast %37 : tensor<32x1x!tt.ptr<f16>, #blocked> -> tensor<32x32x!tt.ptr<f16>, #blocked>
    %39 = tt.addptr %38, %9 : tensor<32x32x!tt.ptr<f16>, #blocked>, tensor<32x32xi32, #blocked>
    %40 = ttg.memdesc_index %11[%c1_i32] : !ttg.memdesc<3x32x32xf16, #shared, #smem, mutable> -> !ttg.memdesc<32x32xf16, #shared, #smem, mutable>
    %41 = ttg.async_copy_global_to_local %39, %40 mask %32 {contiguity = 8 : i32} : tensor<32x32x!tt.ptr<f16>, #blocked> -> <32x32xf16, #shared, #smem, mutable>
    %42 = ttg.async_commit_group tokens %41
    %43 = arith.cmpi sgt, %arg3, %c2_i32 : i32
    %44 = arith.addi %0, %cst_0 : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked}>>
    %45 = arith.addi %1, %cst : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked}>>
    %46 = tt.expand_dims %44 {axis = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked}>> -> tensor<1x32xi32, #blocked>
    %47 = tt.broadcast %46 : tensor<1x32xi32, #blocked> -> tensor<32x32xi32, #blocked>
    %48 = tt.addptr %6, %47 : tensor<32x32x!tt.ptr<f16>, #blocked>, tensor<32x32xi32, #blocked>
    %49 = ttg.memdesc_index %10[%c2_i32] : !ttg.memdesc<3x32x32xf16, #shared, #smem, mutable> -> !ttg.memdesc<32x32xf16, #shared, #smem, mutable>
    %50 = tt.splat %43 : i1 -> tensor<32x32xi1, #blocked>
    %51 = ttg.async_copy_global_to_local %48, %49 mask %50 {contiguity = 8 : i32} : tensor<32x32x!tt.ptr<f16>, #blocked> -> <32x32xf16, #shared, #smem, mutable>
    %52 = ttg.async_commit_group tokens %51
    %53 = tt.expand_dims %45 {axis = 1 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked}>> -> tensor<32x1xi32, #blocked>
    %54 = arith.muli %53, %cst_5 : tensor<32x1xi32, #blocked>
    %55 = tt.addptr %7, %54 : tensor<32x1x!tt.ptr<f16>, #blocked>, tensor<32x1xi32, #blocked>
    %56 = tt.broadcast %55 : tensor<32x1x!tt.ptr<f16>, #blocked> -> tensor<32x32x!tt.ptr<f16>, #blocked>
    %57 = tt.addptr %56, %9 : tensor<32x32x!tt.ptr<f16>, #blocked>, tensor<32x32xi32, #blocked>
    %58 = ttg.memdesc_index %11[%c2_i32] : !ttg.memdesc<3x32x32xf16, #shared, #smem, mutable> -> !ttg.memdesc<32x32xf16, #shared, #smem, mutable>
    %59 = ttg.async_copy_global_to_local %57, %58 mask %50 {contiguity = 8 : i32} : tensor<32x32x!tt.ptr<f16>, #blocked> -> <32x32xf16, #shared, #smem, mutable>
    %60 = ttg.async_commit_group tokens %59
    %61:9 = scf.for %arg4 = %c0_i32 to %arg3 step %c1_i32 iter_args(%arg5 = %cst_6, %arg6 = %c2_i32, %arg7 = %c-1_i32, %arg8 = %17, %arg9 = %34, %arg10 = %52, %arg11 = %24, %arg12 = %42, %arg13 = %60) -> (tensor<32x32xf32, #mma>, i32, i32, !ttg.async.token, !ttg.async.token, !ttg.async.token, !ttg.async.token, !ttg.async.token, !ttg.async.token)  : i32 {
      %74 = arith.subi %arg3, %c3_i32 : i32
      %75 = arith.cmpi slt, %arg4, %74 : i32
      %76 = arith.addi %arg7, %c1_i32 : i32
      %77 = arith.cmpi sge, %76, %c3_i32 : i32
      %78 = arith.select %77, %c0_i32, %76 : i32
      %79 = ttg.async_wait %arg8, %arg11 {num = 4 : i32}
      %80 = ttg.memdesc_index %10[%78] : !ttg.memdesc<3x32x32xf16, #shared, #smem, mutable> -> !ttg.memdesc<32x32xf16, #shared, #smem, mutable>
      %81 = ttg.local_load %80 token %79 : !ttg.memdesc<32x32xf16, #shared, #smem, mutable> -> tensor<32x32xf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 2}>>
      %82 = ttg.memdesc_index %11[%78] : !ttg.memdesc<3x32x32xf16, #shared, #smem, mutable> -> !ttg.memdesc<32x32xf16, #shared, #smem, mutable>
      %83 = ttg.local_load %82 token %79 : !ttg.memdesc<32x32xf16, #shared, #smem, mutable> -> tensor<32x32xf16, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 2}>>
      %84 = tt.dot %81, %83, %arg5, inputPrecision = tf32 : tensor<32x32xf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 2}>> * tensor<32x32xf16, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 2}>> -> tensor<32x32xf32, #mma>
      %85 = arith.addi %arg6, %c1_i32 : i32
      %86 = arith.cmpi sge, %85, %c3_i32 : i32
      %87 = arith.select %86, %c0_i32, %85 : i32
      %88 = arith.addi %arg4, %c3_i32 : i32
      %89 = arith.muli %88, %c32_i32 : i32
      %90 = tt.splat %89 : i32 -> tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked}>>
      %91 = tt.splat %89 : i32 -> tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked}>>
      %92 = arith.addi %90, %0 : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked}>>
      %93 = arith.addi %91, %1 : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked}>>
      %94 = tt.expand_dims %92 {axis = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked}>> -> tensor<1x32xi32, #blocked>
      %95 = tt.broadcast %94 : tensor<1x32xi32, #blocked> -> tensor<32x32xi32, #blocked>
      %96 = tt.addptr %6, %95 : tensor<32x32x!tt.ptr<f16>, #blocked>, tensor<32x32xi32, #blocked>
      %97 = ttg.memdesc_index %10[%87] : !ttg.memdesc<3x32x32xf16, #shared, #smem, mutable> -> !ttg.memdesc<32x32xf16, #shared, #smem, mutable>
      %98 = tt.splat %75 : i1 -> tensor<32x32xi1, #blocked>
      %99 = ttg.async_copy_global_to_local %96, %97 mask %98 {contiguity = 8 : i32} : tensor<32x32x!tt.ptr<f16>, #blocked> -> <32x32xf16, #shared, #smem, mutable>
      %100 = ttg.async_commit_group tokens %99
      %101 = tt.expand_dims %93 {axis = 1 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked}>> -> tensor<32x1xi32, #blocked>
      %102 = arith.muli %101, %cst_5 : tensor<32x1xi32, #blocked>
      %103 = tt.addptr %7, %102 : tensor<32x1x!tt.ptr<f16>, #blocked>, tensor<32x1xi32, #blocked>
      %104 = tt.broadcast %103 : tensor<32x1x!tt.ptr<f16>, #blocked> -> tensor<32x32x!tt.ptr<f16>, #blocked>
      %105 = tt.addptr %104, %9 : tensor<32x32x!tt.ptr<f16>, #blocked>, tensor<32x32xi32, #blocked>
      %106 = ttg.memdesc_index %11[%87] : !ttg.memdesc<3x32x32xf16, #shared, #smem, mutable> -> !ttg.memdesc<32x32xf16, #shared, #smem, mutable>
      %107 = ttg.async_copy_global_to_local %105, %106 mask %98 {contiguity = 8 : i32} : tensor<32x32x!tt.ptr<f16>, #blocked> -> <32x32xf16, #shared, #smem, mutable>
      %108 = ttg.async_commit_group tokens %107
      scf.yield %84, %87, %78, %arg9, %arg10, %100, %arg12, %arg13, %108 : tensor<32x32xf32, #mma>, i32, i32, !ttg.async.token, !ttg.async.token, !ttg.async.token, !ttg.async.token, !ttg.async.token, !ttg.async.token
    }
    %62 = ttg.async_wait {num = 0 : i32}
    ttg.local_dealloc %11 : !ttg.memdesc<3x32x32xf16, #shared, #smem, mutable>
    ttg.local_dealloc %10 : !ttg.memdesc<3x32x32xf16, #shared, #smem, mutable>
    %63 = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked1}>>
    %64 = tt.expand_dims %63 {axis = 1 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked1}>> -> tensor<32x1xi32, #blocked1>
    %65 = arith.muli %64, %cst_4 : tensor<32x1xi32, #blocked1>
    %66 = tt.splat %arg2 : !tt.ptr<f32> -> tensor<32x1x!tt.ptr<f32>, #blocked1>
    %67 = tt.addptr %66, %65 : tensor<32x1x!tt.ptr<f32>, #blocked1>, tensor<32x1xi32, #blocked1>
    %68 = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked1}>>
    %69 = tt.expand_dims %68 {axis = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked1}>> -> tensor<1x32xi32, #blocked1>
    %70 = tt.broadcast %67 : tensor<32x1x!tt.ptr<f32>, #blocked1> -> tensor<32x32x!tt.ptr<f32>, #blocked1>
    %71 = tt.broadcast %69 : tensor<1x32xi32, #blocked1> -> tensor<32x32xi32, #blocked1>
    %72 = tt.addptr %70, %71 : tensor<32x32x!tt.ptr<f32>, #blocked1>, tensor<32x32xi32, #blocked1>
    %73 = ttg.convert_layout %61#0 : tensor<32x32xf32, #mma> -> tensor<32x32xf32, #blocked1>
    tt.store %72, %73 : tensor<32x32x!tt.ptr<f32>, #blocked1>
    tt.return
  }
}

