#blocked = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [4, 8], warpsPerCTA = [4, 1], order = [1, 0]}>
#blocked1 = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [8, 4], warpsPerCTA = [4, 1], order = [1, 0]}>
#blocked2 = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [2, 16], warpsPerCTA = [4, 1], order = [1, 0]}>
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
    %cst_1 = arith.constant dense<0.000000e+00> : tensor<32x64xf32, #mma>
    %c0_i32 = arith.constant 0 : i32
    %c128_i32 = arith.constant 128 : i32
    %cst_2 = arith.constant dense<0.000000e+00> : tensor<32x64xf16, #blocked>
    %cst_3 = arith.constant dense<0.000000e+00> : tensor<32x32xf16, #blocked1>
    %c32_i32 = arith.constant 32 : i32
    %c64_i32 = arith.constant 64 : i32
    %cst_4 = arith.constant dense<128> : tensor<32x1xi32, #blocked2>
    %cst_5 = arith.constant dense<128> : tensor<32x1xi32, #blocked>
    %cst_6 = arith.constant dense<128> : tensor<32x1xi32, #blocked1>
    %cst_7 = arith.constant dense<64> : tensor<32x1xi32, #blocked2>
    %cst_8 = arith.constant dense<64> : tensor<32x1xi32, #blocked1>
    %cst_9 = arith.constant dense<128> : tensor<1x32xi32, #blocked1>
    %cst_10 = arith.constant dense<128> : tensor<1x64xi32, #blocked2>
    %cst_11 = arith.constant dense<128> : tensor<1x64xi32, #blocked>
    %cst_12 = arith.constant dense<128> : tensor<64xi32, #ttg.slice<{dim = 0, parent = #mma}>>
    %cst_13 = arith.constant dense<0.000000e+00> : tensor<64xf32, #ttg.slice<{dim = 0, parent = #mma}>>
    %0 = tt.get_program_id x : i32
    %1 = arith.muli %0, %c32_i32 : i32
    %2 = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked1}>>
    %3 = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked1}>>
    %4 = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked}>>
    %5 = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked2}>>
    %6 = tt.splat %1 : i32 -> tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked1}>>
    %7 = tt.splat %1 : i32 -> tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked2}>>
    %8 = arith.addi %6, %2 : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked1}>>
    %9 = arith.addi %7, %5 : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked2}>>
    %10 = tt.get_program_id y : i32
    %11 = arith.muli %10, %c64_i32 : i32
    %12 = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 0, parent = #blocked}>>
    %13 = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 0, parent = #mma}>>
    %14 = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 0, parent = #blocked2}>>
    %15 = tt.splat %11 : i32 -> tensor<64xi32, #ttg.slice<{dim = 0, parent = #blocked}>>
    %16 = tt.splat %11 : i32 -> tensor<64xi32, #ttg.slice<{dim = 0, parent = #mma}>>
    %17 = tt.splat %11 : i32 -> tensor<64xi32, #ttg.slice<{dim = 0, parent = #blocked2}>>
    %18 = arith.addi %15, %12 : tensor<64xi32, #ttg.slice<{dim = 0, parent = #blocked}>>
    %19 = arith.addi %16, %13 : tensor<64xi32, #ttg.slice<{dim = 0, parent = #mma}>>
    %20 = arith.addi %17, %14 : tensor<64xi32, #ttg.slice<{dim = 0, parent = #blocked2}>>
    %21 = tt.expand_dims %8 {axis = 1 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked1}>> -> tensor<32x1xi32, #blocked1>
    %22 = arith.muli %21, %cst_6 : tensor<32x1xi32, #blocked1>
    %23 = tt.splat %arg0 : !tt.ptr<f16> -> tensor<32x1x!tt.ptr<f16>, #blocked1>
    %24 = tt.addptr %23, %22 : tensor<32x1x!tt.ptr<f16>, #blocked1>, tensor<32x1xi32, #blocked1>
    %25 = tt.broadcast %24 : tensor<32x1x!tt.ptr<f16>, #blocked1> -> tensor<32x32x!tt.ptr<f16>, #blocked1>
    %26 = arith.cmpi slt, %21, %cst_8 : tensor<32x1xi32, #blocked1>
    %27 = tt.broadcast %26 : tensor<32x1xi1, #blocked1> -> tensor<32x32xi1, #blocked1>
    %28 = tt.splat %arg1 : !tt.ptr<f16> -> tensor<32x1x!tt.ptr<f16>, #blocked>
    %29 = tt.expand_dims %18 {axis = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 0, parent = #blocked}>> -> tensor<1x64xi32, #blocked>
    %30 = tt.broadcast %29 : tensor<1x64xi32, #blocked> -> tensor<32x64xi32, #blocked>
    %31 = arith.cmpi slt, %29, %cst_11 : tensor<1x64xi32, #blocked>
    %32 = tt.broadcast %31 : tensor<1x64xi1, #blocked> -> tensor<32x64xi1, #blocked>
    %33 = ttg.local_alloc : () -> !ttg.memdesc<2x32x32xf16, #shared, #smem, mutable>
    %34 = ttg.local_alloc : () -> !ttg.memdesc<2x32x64xf16, #shared1, #smem, mutable>
    %35 = tt.expand_dims %3 {axis = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked1}>> -> tensor<1x32xi32, #blocked1>
    %36 = tt.broadcast %35 : tensor<1x32xi32, #blocked1> -> tensor<32x32xi32, #blocked1>
    %37 = tt.addptr %25, %36 : tensor<32x32x!tt.ptr<f16>, #blocked1>, tensor<32x32xi32, #blocked1>
    %38 = arith.cmpi slt, %35, %cst_9 : tensor<1x32xi32, #blocked1>
    %39 = tt.broadcast %38 : tensor<1x32xi1, #blocked1> -> tensor<32x32xi1, #blocked1>
    %40 = arith.andi %27, %39 : tensor<32x32xi1, #blocked1>
    %41 = ttg.memdesc_index %33[%c0_i32] : !ttg.memdesc<2x32x32xf16, #shared, #smem, mutable> -> !ttg.memdesc<32x32xf16, #shared, #smem, mutable>
    %42 = ttg.async_copy_global_to_local %37, %41 mask %40 other %cst_3 {contiguity = 8 : i32} : tensor<32x32x!tt.ptr<f16>, #blocked1> -> <32x32xf16, #shared, #smem, mutable>
    %43 = ttg.async_commit_group tokens %42
    %44 = tt.expand_dims %4 {axis = 1 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked}>> -> tensor<32x1xi32, #blocked>
    %45 = arith.muli %44, %cst_5 : tensor<32x1xi32, #blocked>
    %46 = tt.addptr %28, %45 : tensor<32x1x!tt.ptr<f16>, #blocked>, tensor<32x1xi32, #blocked>
    %47 = tt.broadcast %46 : tensor<32x1x!tt.ptr<f16>, #blocked> -> tensor<32x64x!tt.ptr<f16>, #blocked>
    %48 = tt.addptr %47, %30 : tensor<32x64x!tt.ptr<f16>, #blocked>, tensor<32x64xi32, #blocked>
    %49 = arith.cmpi slt, %44, %cst_5 : tensor<32x1xi32, #blocked>
    %50 = tt.broadcast %49 : tensor<32x1xi1, #blocked> -> tensor<32x64xi1, #blocked>
    %51 = arith.andi %50, %32 : tensor<32x64xi1, #blocked>
    %52 = ttg.memdesc_index %34[%c0_i32] : !ttg.memdesc<2x32x64xf16, #shared1, #smem, mutable> -> !ttg.memdesc<32x64xf16, #shared1, #smem, mutable>
    %53 = ttg.async_copy_global_to_local %48, %52 mask %51 other %cst_2 {contiguity = 8 : i32} : tensor<32x64x!tt.ptr<f16>, #blocked> -> <32x64xf16, #shared1, #smem, mutable>
    %54 = ttg.async_commit_group tokens %53
    %55 = arith.addi %3, %cst_0 : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked1}>>
    %56 = arith.addi %4, %cst : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked}>>
    %57 = tt.expand_dims %55 {axis = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked1}>> -> tensor<1x32xi32, #blocked1>
    %58 = tt.broadcast %57 : tensor<1x32xi32, #blocked1> -> tensor<32x32xi32, #blocked1>
    %59 = tt.addptr %25, %58 : tensor<32x32x!tt.ptr<f16>, #blocked1>, tensor<32x32xi32, #blocked1>
    %60 = arith.cmpi slt, %57, %cst_9 : tensor<1x32xi32, #blocked1>
    %61 = tt.broadcast %60 : tensor<1x32xi1, #blocked1> -> tensor<32x32xi1, #blocked1>
    %62 = arith.andi %27, %61 : tensor<32x32xi1, #blocked1>
    %63 = ttg.memdesc_index %33[%c1_i32] : !ttg.memdesc<2x32x32xf16, #shared, #smem, mutable> -> !ttg.memdesc<32x32xf16, #shared, #smem, mutable>
    %64 = ttg.async_copy_global_to_local %59, %63 mask %62 other %cst_3 {contiguity = 8 : i32} : tensor<32x32x!tt.ptr<f16>, #blocked1> -> <32x32xf16, #shared, #smem, mutable>
    %65 = ttg.async_commit_group tokens %64
    %66 = tt.expand_dims %56 {axis = 1 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked}>> -> tensor<32x1xi32, #blocked>
    %67 = arith.muli %66, %cst_5 : tensor<32x1xi32, #blocked>
    %68 = tt.addptr %28, %67 : tensor<32x1x!tt.ptr<f16>, #blocked>, tensor<32x1xi32, #blocked>
    %69 = tt.broadcast %68 : tensor<32x1x!tt.ptr<f16>, #blocked> -> tensor<32x64x!tt.ptr<f16>, #blocked>
    %70 = tt.addptr %69, %30 : tensor<32x64x!tt.ptr<f16>, #blocked>, tensor<32x64xi32, #blocked>
    %71 = arith.cmpi slt, %66, %cst_5 : tensor<32x1xi32, #blocked>
    %72 = tt.broadcast %71 : tensor<32x1xi1, #blocked> -> tensor<32x64xi1, #blocked>
    %73 = arith.andi %72, %32 : tensor<32x64xi1, #blocked>
    %74 = ttg.memdesc_index %34[%c1_i32] : !ttg.memdesc<2x32x64xf16, #shared1, #smem, mutable> -> !ttg.memdesc<32x64xf16, #shared1, #smem, mutable>
    %75 = ttg.async_copy_global_to_local %70, %74 mask %73 other %cst_2 {contiguity = 8 : i32} : tensor<32x64x!tt.ptr<f16>, #blocked> -> <32x64xf16, #shared1, #smem, mutable>
    %76 = ttg.async_commit_group tokens %75
    %77:7 = scf.for %arg4 = %c0_i32 to %c128_i32 step %c32_i32 iter_args(%arg5 = %cst_1, %arg6 = %c1_i32, %arg7 = %c-1_i32, %arg8 = %43, %arg9 = %65, %arg10 = %54, %arg11 = %76) -> (tensor<32x64xf32, #mma>, i32, i32, !ttg.async.token, !ttg.async.token, !ttg.async.token, !ttg.async.token)  : i32 {
      %101 = arith.cmpi slt, %arg4, %c64_i32 : i32
      %102 = arith.addi %arg7, %c1_i32 : i32
      %103 = arith.cmpi sge, %102, %c2_i32 : i32
      %104 = arith.select %103, %c0_i32, %102 : i32
      %105 = ttg.async_wait %arg8, %arg10 {num = 2 : i32}
      %106 = ttg.memdesc_index %33[%104] : !ttg.memdesc<2x32x32xf16, #shared, #smem, mutable> -> !ttg.memdesc<32x32xf16, #shared, #smem, mutable>
      %107 = ttg.local_load %106 token %105 : !ttg.memdesc<32x32xf16, #shared, #smem, mutable> -> tensor<32x32xf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 2}>>
      %108 = ttg.memdesc_index %34[%104] : !ttg.memdesc<2x32x64xf16, #shared1, #smem, mutable> -> !ttg.memdesc<32x64xf16, #shared1, #smem, mutable>
      %109 = ttg.local_load %108 token %105 : !ttg.memdesc<32x64xf16, #shared1, #smem, mutable> -> tensor<32x64xf16, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 2}>>
      %110 = tt.dot %107, %109, %arg5, inputPrecision = tf32 : tensor<32x32xf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 2}>> * tensor<32x64xf16, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 2}>> -> tensor<32x64xf32, #mma>
      %111 = arith.addi %arg6, %c1_i32 : i32
      %112 = arith.cmpi sge, %111, %c2_i32 : i32
      %113 = arith.select %112, %c0_i32, %111 : i32
      %114 = arith.addi %arg4, %c64_i32 : i32
      %115 = tt.splat %114 : i32 -> tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked1}>>
      %116 = tt.splat %114 : i32 -> tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked}>>
      %117 = arith.addi %115, %3 : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked1}>>
      %118 = arith.addi %116, %4 : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked}>>
      %119 = tt.expand_dims %117 {axis = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked1}>> -> tensor<1x32xi32, #blocked1>
      %120 = tt.broadcast %119 : tensor<1x32xi32, #blocked1> -> tensor<32x32xi32, #blocked1>
      %121 = tt.addptr %25, %120 : tensor<32x32x!tt.ptr<f16>, #blocked1>, tensor<32x32xi32, #blocked1>
      %122 = arith.cmpi slt, %119, %cst_9 : tensor<1x32xi32, #blocked1>
      %123 = tt.broadcast %122 : tensor<1x32xi1, #blocked1> -> tensor<32x32xi1, #blocked1>
      %124 = arith.andi %27, %123 : tensor<32x32xi1, #blocked1>
      %125 = ttg.memdesc_index %33[%113] : !ttg.memdesc<2x32x32xf16, #shared, #smem, mutable> -> !ttg.memdesc<32x32xf16, #shared, #smem, mutable>
      %126 = tt.splat %101 : i1 -> tensor<32x32xi1, #blocked1>
      %127 = arith.andi %126, %124 : tensor<32x32xi1, #blocked1>
      %128 = ttg.async_copy_global_to_local %121, %125 mask %127 other %cst_3 {contiguity = 8 : i32} : tensor<32x32x!tt.ptr<f16>, #blocked1> -> <32x32xf16, #shared, #smem, mutable>
      %129 = ttg.async_commit_group tokens %128
      %130 = tt.expand_dims %118 {axis = 1 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked}>> -> tensor<32x1xi32, #blocked>
      %131 = arith.muli %130, %cst_5 : tensor<32x1xi32, #blocked>
      %132 = tt.addptr %28, %131 : tensor<32x1x!tt.ptr<f16>, #blocked>, tensor<32x1xi32, #blocked>
      %133 = tt.broadcast %132 : tensor<32x1x!tt.ptr<f16>, #blocked> -> tensor<32x64x!tt.ptr<f16>, #blocked>
      %134 = tt.addptr %133, %30 : tensor<32x64x!tt.ptr<f16>, #blocked>, tensor<32x64xi32, #blocked>
      %135 = arith.cmpi slt, %130, %cst_5 : tensor<32x1xi32, #blocked>
      %136 = tt.broadcast %135 : tensor<32x1xi1, #blocked> -> tensor<32x64xi1, #blocked>
      %137 = arith.andi %136, %32 : tensor<32x64xi1, #blocked>
      %138 = ttg.memdesc_index %34[%113] : !ttg.memdesc<2x32x64xf16, #shared1, #smem, mutable> -> !ttg.memdesc<32x64xf16, #shared1, #smem, mutable>
      %139 = tt.splat %101 : i1 -> tensor<32x64xi1, #blocked>
      %140 = arith.andi %139, %137 : tensor<32x64xi1, #blocked>
      %141 = ttg.async_copy_global_to_local %134, %138 mask %140 other %cst_2 {contiguity = 8 : i32} : tensor<32x64x!tt.ptr<f16>, #blocked> -> <32x64xf16, #shared1, #smem, mutable>
      %142 = ttg.async_commit_group tokens %141
      scf.yield %110, %113, %104, %arg9, %129, %arg11, %142 : tensor<32x64xf32, #mma>, i32, i32, !ttg.async.token, !ttg.async.token, !ttg.async.token, !ttg.async.token
    }
    %78 = ttg.async_wait {num = 0 : i32}
    ttg.local_dealloc %34 : !ttg.memdesc<2x32x64xf16, #shared1, #smem, mutable>
    ttg.local_dealloc %33 : !ttg.memdesc<2x32x32xf16, #shared, #smem, mutable>
    %79 = tt.splat %arg2 : !tt.ptr<f32> -> tensor<64x!tt.ptr<f32>, #ttg.slice<{dim = 0, parent = #mma}>>
    %80 = tt.addptr %79, %19 : tensor<64x!tt.ptr<f32>, #ttg.slice<{dim = 0, parent = #mma}>>, tensor<64xi32, #ttg.slice<{dim = 0, parent = #mma}>>
    %81 = arith.cmpi slt, %19, %cst_12 : tensor<64xi32, #ttg.slice<{dim = 0, parent = #mma}>>
    %82 = tt.load %80, %81, %cst_13 : tensor<64x!tt.ptr<f32>, #ttg.slice<{dim = 0, parent = #mma}>>
    %83 = tt.expand_dims %82 {axis = 0 : i32} : tensor<64xf32, #ttg.slice<{dim = 0, parent = #mma}>> -> tensor<1x64xf32, #mma>
    %84 = tt.broadcast %83 : tensor<1x64xf32, #mma> -> tensor<32x64xf32, #mma>
    %85 = arith.addf %77#0, %84 : tensor<32x64xf32, #mma>
    %86 = arith.maxnumf %85, %cst_1 : tensor<32x64xf32, #mma>
    %87 = tt.expand_dims %9 {axis = 1 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked2}>> -> tensor<32x1xi32, #blocked2>
    %88 = arith.muli %87, %cst_4 : tensor<32x1xi32, #blocked2>
    %89 = tt.splat %arg3 : !tt.ptr<f32> -> tensor<32x1x!tt.ptr<f32>, #blocked2>
    %90 = tt.addptr %89, %88 : tensor<32x1x!tt.ptr<f32>, #blocked2>, tensor<32x1xi32, #blocked2>
    %91 = tt.expand_dims %20 {axis = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 0, parent = #blocked2}>> -> tensor<1x64xi32, #blocked2>
    %92 = tt.broadcast %90 : tensor<32x1x!tt.ptr<f32>, #blocked2> -> tensor<32x64x!tt.ptr<f32>, #blocked2>
    %93 = tt.broadcast %91 : tensor<1x64xi32, #blocked2> -> tensor<32x64xi32, #blocked2>
    %94 = tt.addptr %92, %93 : tensor<32x64x!tt.ptr<f32>, #blocked2>, tensor<32x64xi32, #blocked2>
    %95 = arith.cmpi slt, %87, %cst_7 : tensor<32x1xi32, #blocked2>
    %96 = arith.cmpi slt, %91, %cst_10 : tensor<1x64xi32, #blocked2>
    %97 = tt.broadcast %95 : tensor<32x1xi1, #blocked2> -> tensor<32x64xi1, #blocked2>
    %98 = tt.broadcast %96 : tensor<1x64xi1, #blocked2> -> tensor<32x64xi1, #blocked2>
    %99 = arith.andi %97, %98 : tensor<32x64xi1, #blocked2>
    %100 = ttg.convert_layout %86 : tensor<32x64xf32, #mma> -> tensor<32x64xf32, #blocked2>
    tt.store %94, %100, %99 : tensor<32x64x!tt.ptr<f32>, #blocked2>
    tt.return
  }
}

