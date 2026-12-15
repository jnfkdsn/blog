#blocked = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [2, 16], warpsPerCTA = [4, 1], order = [1, 0]}>
#blocked1 = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [8, 4], warpsPerCTA = [4, 1], order = [1, 0]}>
#blocked2 = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [1, 32], warpsPerCTA = [4, 1], order = [1, 0]}>
#mma = #ttg.nvidia_mma<{versionMajor = 2, versionMinor = 0, warpsPerCTA = [1, 4], instrShape = [16, 8]}>
#shared = #ttg.swizzled_shared<{vec = 8, perPhase = 2, maxPhase = 4, order = [1, 0]}>
#shared1 = #ttg.swizzled_shared<{vec = 8, perPhase = 1, maxPhase = 8, order = [1, 0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:89", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @matmul(%arg0: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %arg1: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %arg2: !tt.ptr<f32> {tt.divisibility = 16 : i32}, %arg3: !tt.ptr<f32> {tt.divisibility = 16 : i32}) attributes {noinline = false} {
    %cst = arith.constant dense<32> : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked}>>
    %cst_0 = arith.constant dense<32> : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked1}>>
    %c2_i32 = arith.constant 2 : i32
    %c1_i32 = arith.constant 1 : i32
    %c-1_i32 = arith.constant -1 : i32
    %cst_1 = arith.constant dense<128> : tensor<64x1xi32, #blocked2>
    %cst_2 = arith.constant dense<128> : tensor<64x1xi32, #blocked1>
    %cst_3 = arith.constant dense<64> : tensor<64x1xi32, #blocked2>
    %cst_4 = arith.constant dense<64> : tensor<64x1xi32, #blocked1>
    %cst_5 = arith.constant dense<128> : tensor<1x32xi32, #blocked1>
    %cst_6 = arith.constant dense<128> : tensor<32x1xi32, #blocked>
    %cst_7 = arith.constant dense<128> : tensor<1x128xi32, #blocked2>
    %cst_8 = arith.constant dense<128> : tensor<1x128xi32, #blocked>
    %c0_i32 = arith.constant 0 : i32
    %c32_i32 = arith.constant 32 : i32
    %c128_i32 = arith.constant 128 : i32
    %c64_i32 = arith.constant 64 : i32
    %cst_9 = arith.constant dense<0.000000e+00> : tensor<64x32xf16, #blocked1>
    %cst_10 = arith.constant dense<0.000000e+00> : tensor<32x128xf16, #blocked>
    %cst_11 = arith.constant dense<0.000000e+00> : tensor<64x128xf32, #mma>
    %0 = tt.get_program_id x : i32
    %1 = arith.muli %0, %c64_i32 : i32
    %2 = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 1, parent = #blocked1}>>
    %3 = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 1, parent = #blocked2}>>
    %4 = tt.splat %1 : i32 -> tensor<64xi32, #ttg.slice<{dim = 1, parent = #blocked1}>>
    %5 = tt.splat %1 : i32 -> tensor<64xi32, #ttg.slice<{dim = 1, parent = #blocked2}>>
    %6 = arith.addi %4, %2 : tensor<64xi32, #ttg.slice<{dim = 1, parent = #blocked1}>>
    %7 = arith.addi %5, %3 : tensor<64xi32, #ttg.slice<{dim = 1, parent = #blocked2}>>
    %8 = tt.get_program_id y : i32
    %9 = arith.muli %8, %c128_i32 : i32
    %10 = tt.make_range {end = 128 : i32, start = 0 : i32} : tensor<128xi32, #ttg.slice<{dim = 0, parent = #blocked}>>
    %11 = tt.make_range {end = 128 : i32, start = 0 : i32} : tensor<128xi32, #ttg.slice<{dim = 0, parent = #blocked2}>>
    %12 = tt.splat %9 : i32 -> tensor<128xi32, #ttg.slice<{dim = 0, parent = #blocked}>>
    %13 = tt.splat %9 : i32 -> tensor<128xi32, #ttg.slice<{dim = 0, parent = #blocked2}>>
    %14 = arith.addi %12, %10 : tensor<128xi32, #ttg.slice<{dim = 0, parent = #blocked}>>
    %15 = arith.addi %13, %11 : tensor<128xi32, #ttg.slice<{dim = 0, parent = #blocked2}>>
    %16 = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked1}>>
    %17 = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked}>>
    %18 = tt.expand_dims %6 {axis = 1 : i32} : tensor<64xi32, #ttg.slice<{dim = 1, parent = #blocked1}>> -> tensor<64x1xi32, #blocked1>
    %19 = arith.muli %18, %cst_2 : tensor<64x1xi32, #blocked1>
    %20 = tt.splat %arg0 : !tt.ptr<f16> -> tensor<64x1x!tt.ptr<f16>, #blocked1>
    %21 = tt.addptr %20, %19 : tensor<64x1x!tt.ptr<f16>, #blocked1>, tensor<64x1xi32, #blocked1>
    %22 = tt.broadcast %21 : tensor<64x1x!tt.ptr<f16>, #blocked1> -> tensor<64x32x!tt.ptr<f16>, #blocked1>
    %23 = arith.cmpi slt, %18, %cst_4 : tensor<64x1xi32, #blocked1>
    %24 = tt.broadcast %23 : tensor<64x1xi1, #blocked1> -> tensor<64x32xi1, #blocked1>
    %25 = tt.splat %arg1 : !tt.ptr<f16> -> tensor<32x1x!tt.ptr<f16>, #blocked>
    %26 = tt.expand_dims %14 {axis = 0 : i32} : tensor<128xi32, #ttg.slice<{dim = 0, parent = #blocked}>> -> tensor<1x128xi32, #blocked>
    %27 = tt.broadcast %26 : tensor<1x128xi32, #blocked> -> tensor<32x128xi32, #blocked>
    %28 = arith.cmpi slt, %26, %cst_8 : tensor<1x128xi32, #blocked>
    %29 = tt.broadcast %28 : tensor<1x128xi1, #blocked> -> tensor<32x128xi1, #blocked>
    %30 = ttg.local_alloc : () -> !ttg.memdesc<2x64x32xf16, #shared, #smem, mutable>
    %31 = ttg.local_alloc : () -> !ttg.memdesc<2x32x128xf16, #shared1, #smem, mutable>
    %32 = tt.expand_dims %16 {axis = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked1}>> -> tensor<1x32xi32, #blocked1>
    %33 = tt.broadcast %32 : tensor<1x32xi32, #blocked1> -> tensor<64x32xi32, #blocked1>
    %34 = tt.addptr %22, %33 : tensor<64x32x!tt.ptr<f16>, #blocked1>, tensor<64x32xi32, #blocked1>
    %35 = arith.cmpi slt, %32, %cst_5 : tensor<1x32xi32, #blocked1>
    %36 = tt.broadcast %35 : tensor<1x32xi1, #blocked1> -> tensor<64x32xi1, #blocked1>
    %37 = arith.andi %24, %36 : tensor<64x32xi1, #blocked1>
    %38 = ttg.memdesc_index %30[%c0_i32] : !ttg.memdesc<2x64x32xf16, #shared, #smem, mutable> -> !ttg.memdesc<64x32xf16, #shared, #smem, mutable>
    %39 = ttg.async_copy_global_to_local %34, %38 mask %37 other %cst_9 {contiguity = 8 : i32} : tensor<64x32x!tt.ptr<f16>, #blocked1> -> <64x32xf16, #shared, #smem, mutable>
    %40 = ttg.async_commit_group tokens %39
    %41 = tt.expand_dims %17 {axis = 1 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked}>> -> tensor<32x1xi32, #blocked>
    %42 = arith.muli %41, %cst_6 : tensor<32x1xi32, #blocked>
    %43 = tt.addptr %25, %42 : tensor<32x1x!tt.ptr<f16>, #blocked>, tensor<32x1xi32, #blocked>
    %44 = tt.broadcast %43 : tensor<32x1x!tt.ptr<f16>, #blocked> -> tensor<32x128x!tt.ptr<f16>, #blocked>
    %45 = tt.addptr %44, %27 : tensor<32x128x!tt.ptr<f16>, #blocked>, tensor<32x128xi32, #blocked>
    %46 = arith.cmpi slt, %41, %cst_6 : tensor<32x1xi32, #blocked>
    %47 = tt.broadcast %46 : tensor<32x1xi1, #blocked> -> tensor<32x128xi1, #blocked>
    %48 = arith.andi %47, %29 : tensor<32x128xi1, #blocked>
    %49 = ttg.memdesc_index %31[%c0_i32] : !ttg.memdesc<2x32x128xf16, #shared1, #smem, mutable> -> !ttg.memdesc<32x128xf16, #shared1, #smem, mutable>
    %50 = ttg.async_copy_global_to_local %45, %49 mask %48 other %cst_10 {contiguity = 8 : i32} : tensor<32x128x!tt.ptr<f16>, #blocked> -> <32x128xf16, #shared1, #smem, mutable>
    %51 = ttg.async_commit_group tokens %50
    %52 = arith.addi %16, %cst_0 : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked1}>>
    %53 = arith.addi %17, %cst : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked}>>
    %54 = tt.expand_dims %52 {axis = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked1}>> -> tensor<1x32xi32, #blocked1>
    %55 = tt.broadcast %54 : tensor<1x32xi32, #blocked1> -> tensor<64x32xi32, #blocked1>
    %56 = tt.addptr %22, %55 : tensor<64x32x!tt.ptr<f16>, #blocked1>, tensor<64x32xi32, #blocked1>
    %57 = arith.cmpi slt, %54, %cst_5 : tensor<1x32xi32, #blocked1>
    %58 = tt.broadcast %57 : tensor<1x32xi1, #blocked1> -> tensor<64x32xi1, #blocked1>
    %59 = arith.andi %24, %58 : tensor<64x32xi1, #blocked1>
    %60 = ttg.memdesc_index %30[%c1_i32] : !ttg.memdesc<2x64x32xf16, #shared, #smem, mutable> -> !ttg.memdesc<64x32xf16, #shared, #smem, mutable>
    %61 = ttg.async_copy_global_to_local %56, %60 mask %59 other %cst_9 {contiguity = 8 : i32} : tensor<64x32x!tt.ptr<f16>, #blocked1> -> <64x32xf16, #shared, #smem, mutable>
    %62 = ttg.async_commit_group tokens %61
    %63 = tt.expand_dims %53 {axis = 1 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked}>> -> tensor<32x1xi32, #blocked>
    %64 = arith.muli %63, %cst_6 : tensor<32x1xi32, #blocked>
    %65 = tt.addptr %25, %64 : tensor<32x1x!tt.ptr<f16>, #blocked>, tensor<32x1xi32, #blocked>
    %66 = tt.broadcast %65 : tensor<32x1x!tt.ptr<f16>, #blocked> -> tensor<32x128x!tt.ptr<f16>, #blocked>
    %67 = tt.addptr %66, %27 : tensor<32x128x!tt.ptr<f16>, #blocked>, tensor<32x128xi32, #blocked>
    %68 = arith.cmpi slt, %63, %cst_6 : tensor<32x1xi32, #blocked>
    %69 = tt.broadcast %68 : tensor<32x1xi1, #blocked> -> tensor<32x128xi1, #blocked>
    %70 = arith.andi %69, %29 : tensor<32x128xi1, #blocked>
    %71 = ttg.memdesc_index %31[%c1_i32] : !ttg.memdesc<2x32x128xf16, #shared1, #smem, mutable> -> !ttg.memdesc<32x128xf16, #shared1, #smem, mutable>
    %72 = ttg.async_copy_global_to_local %67, %71 mask %70 other %cst_10 {contiguity = 8 : i32} : tensor<32x128x!tt.ptr<f16>, #blocked> -> <32x128xf16, #shared1, #smem, mutable>
    %73 = ttg.async_commit_group tokens %72
    %74:7 = scf.for %arg4 = %c0_i32 to %c128_i32 step %c32_i32 iter_args(%arg5 = %cst_11, %arg6 = %c1_i32, %arg7 = %c-1_i32, %arg8 = %40, %arg9 = %62, %arg10 = %51, %arg11 = %73) -> (tensor<64x128xf32, #mma>, i32, i32, !ttg.async.token, !ttg.async.token, !ttg.async.token, !ttg.async.token)  : i32 {
      %90 = arith.cmpi slt, %arg4, %c64_i32 : i32
      %91 = arith.addi %arg7, %c1_i32 : i32
      %92 = arith.cmpi sge, %91, %c2_i32 : i32
      %93 = arith.select %92, %c0_i32, %91 : i32
      %94 = ttg.async_wait %arg8, %arg10 {num = 2 : i32}
      %95 = ttg.memdesc_index %30[%93] : !ttg.memdesc<2x64x32xf16, #shared, #smem, mutable> -> !ttg.memdesc<64x32xf16, #shared, #smem, mutable>
      %96 = ttg.local_load %95 token %94 : !ttg.memdesc<64x32xf16, #shared, #smem, mutable> -> tensor<64x32xf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 2}>>
      %97 = ttg.memdesc_index %31[%93] : !ttg.memdesc<2x32x128xf16, #shared1, #smem, mutable> -> !ttg.memdesc<32x128xf16, #shared1, #smem, mutable>
      %98 = ttg.local_load %97 token %94 : !ttg.memdesc<32x128xf16, #shared1, #smem, mutable> -> tensor<32x128xf16, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 2}>>
      %99 = tt.dot %96, %98, %arg5, inputPrecision = tf32 : tensor<64x32xf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 2}>> * tensor<32x128xf16, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 2}>> -> tensor<64x128xf32, #mma>
      %100 = arith.addi %arg6, %c1_i32 : i32
      %101 = arith.cmpi sge, %100, %c2_i32 : i32
      %102 = arith.select %101, %c0_i32, %100 : i32
      %103 = arith.addi %arg4, %c64_i32 : i32
      %104 = tt.splat %103 : i32 -> tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked1}>>
      %105 = tt.splat %103 : i32 -> tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked}>>
      %106 = arith.addi %104, %16 : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked1}>>
      %107 = arith.addi %105, %17 : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked}>>
      %108 = tt.expand_dims %106 {axis = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked1}>> -> tensor<1x32xi32, #blocked1>
      %109 = tt.broadcast %108 : tensor<1x32xi32, #blocked1> -> tensor<64x32xi32, #blocked1>
      %110 = tt.addptr %22, %109 : tensor<64x32x!tt.ptr<f16>, #blocked1>, tensor<64x32xi32, #blocked1>
      %111 = arith.cmpi slt, %108, %cst_5 : tensor<1x32xi32, #blocked1>
      %112 = tt.broadcast %111 : tensor<1x32xi1, #blocked1> -> tensor<64x32xi1, #blocked1>
      %113 = arith.andi %24, %112 : tensor<64x32xi1, #blocked1>
      %114 = ttg.memdesc_index %30[%102] : !ttg.memdesc<2x64x32xf16, #shared, #smem, mutable> -> !ttg.memdesc<64x32xf16, #shared, #smem, mutable>
      %115 = tt.splat %90 : i1 -> tensor<64x32xi1, #blocked1>
      %116 = arith.andi %115, %113 : tensor<64x32xi1, #blocked1>
      %117 = ttg.async_copy_global_to_local %110, %114 mask %116 other %cst_9 {contiguity = 8 : i32} : tensor<64x32x!tt.ptr<f16>, #blocked1> -> <64x32xf16, #shared, #smem, mutable>
      %118 = ttg.async_commit_group tokens %117
      %119 = tt.expand_dims %107 {axis = 1 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked}>> -> tensor<32x1xi32, #blocked>
      %120 = arith.muli %119, %cst_6 : tensor<32x1xi32, #blocked>
      %121 = tt.addptr %25, %120 : tensor<32x1x!tt.ptr<f16>, #blocked>, tensor<32x1xi32, #blocked>
      %122 = tt.broadcast %121 : tensor<32x1x!tt.ptr<f16>, #blocked> -> tensor<32x128x!tt.ptr<f16>, #blocked>
      %123 = tt.addptr %122, %27 : tensor<32x128x!tt.ptr<f16>, #blocked>, tensor<32x128xi32, #blocked>
      %124 = arith.cmpi slt, %119, %cst_6 : tensor<32x1xi32, #blocked>
      %125 = tt.broadcast %124 : tensor<32x1xi1, #blocked> -> tensor<32x128xi1, #blocked>
      %126 = arith.andi %125, %29 : tensor<32x128xi1, #blocked>
      %127 = ttg.memdesc_index %31[%102] : !ttg.memdesc<2x32x128xf16, #shared1, #smem, mutable> -> !ttg.memdesc<32x128xf16, #shared1, #smem, mutable>
      %128 = tt.splat %90 : i1 -> tensor<32x128xi1, #blocked>
      %129 = arith.andi %128, %126 : tensor<32x128xi1, #blocked>
      %130 = ttg.async_copy_global_to_local %123, %127 mask %129 other %cst_10 {contiguity = 8 : i32} : tensor<32x128x!tt.ptr<f16>, #blocked> -> <32x128xf16, #shared1, #smem, mutable>
      %131 = ttg.async_commit_group tokens %130
      scf.yield %99, %102, %93, %arg9, %118, %arg11, %131 : tensor<64x128xf32, #mma>, i32, i32, !ttg.async.token, !ttg.async.token, !ttg.async.token, !ttg.async.token
    }
    %75 = ttg.async_wait {num = 0 : i32}
    ttg.local_dealloc %31 : !ttg.memdesc<2x32x128xf16, #shared1, #smem, mutable>
    ttg.local_dealloc %30 : !ttg.memdesc<2x64x32xf16, #shared, #smem, mutable>
    %76 = tt.expand_dims %7 {axis = 1 : i32} : tensor<64xi32, #ttg.slice<{dim = 1, parent = #blocked2}>> -> tensor<64x1xi32, #blocked2>
    %77 = arith.muli %76, %cst_1 : tensor<64x1xi32, #blocked2>
    %78 = tt.splat %arg3 : !tt.ptr<f32> -> tensor<64x1x!tt.ptr<f32>, #blocked2>
    %79 = tt.addptr %78, %77 : tensor<64x1x!tt.ptr<f32>, #blocked2>, tensor<64x1xi32, #blocked2>
    %80 = tt.expand_dims %15 {axis = 0 : i32} : tensor<128xi32, #ttg.slice<{dim = 0, parent = #blocked2}>> -> tensor<1x128xi32, #blocked2>
    %81 = tt.broadcast %79 : tensor<64x1x!tt.ptr<f32>, #blocked2> -> tensor<64x128x!tt.ptr<f32>, #blocked2>
    %82 = tt.broadcast %80 : tensor<1x128xi32, #blocked2> -> tensor<64x128xi32, #blocked2>
    %83 = tt.addptr %81, %82 : tensor<64x128x!tt.ptr<f32>, #blocked2>, tensor<64x128xi32, #blocked2>
    %84 = arith.cmpi slt, %76, %cst_3 : tensor<64x1xi32, #blocked2>
    %85 = arith.cmpi slt, %80, %cst_7 : tensor<1x128xi32, #blocked2>
    %86 = tt.broadcast %84 : tensor<64x1xi1, #blocked2> -> tensor<64x128xi1, #blocked2>
    %87 = tt.broadcast %85 : tensor<1x128xi1, #blocked2> -> tensor<64x128xi1, #blocked2>
    %88 = arith.andi %86, %87 : tensor<64x128xi1, #blocked2>
    %89 = ttg.convert_layout %74#0 : tensor<64x128xf32, #mma> -> tensor<64x128xf32, #blocked2>
    tt.store %83, %89, %88 : tensor<64x128x!tt.ptr<f32>, #blocked2>
    tt.return
  }
}

