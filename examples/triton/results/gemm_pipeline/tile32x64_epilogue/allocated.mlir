#blocked = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [4, 8], warpsPerCTA = [4, 1], order = [1, 0]}>
#blocked1 = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [2, 16], warpsPerCTA = [4, 1], order = [1, 0]}>
#blocked2 = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [8, 4], warpsPerCTA = [4, 1], order = [1, 0]}>
#mma = #ttg.nvidia_mma<{versionMajor = 2, versionMinor = 0, warpsPerCTA = [1, 4], instrShape = [16, 8]}>
#shared = #ttg.swizzled_shared<{vec = 8, perPhase = 2, maxPhase = 4, order = [1, 0]}>
#shared1 = #ttg.swizzled_shared<{vec = 8, perPhase = 1, maxPhase = 8, order = [1, 0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.shared = 12288 : i32, ttg.target = "cuda:89", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @matmul(%arg0: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %arg1: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %arg2: !tt.ptr<f32> {tt.divisibility = 16 : i32}, %arg3: !tt.ptr<f32> {tt.divisibility = 16 : i32}) attributes {noinline = false} {
    %cst = arith.constant dense<0.000000e+00> : tensor<64xf32, #ttg.slice<{dim = 0, parent = #mma}>>
    %cst_0 = arith.constant dense<128> : tensor<64xi32, #ttg.slice<{dim = 0, parent = #mma}>>
    %cst_1 = arith.constant dense<128> : tensor<1x64xi32, #blocked>
    %cst_2 = arith.constant dense<128> : tensor<1x64xi32, #blocked1>
    %cst_3 = arith.constant dense<128> : tensor<1x32xi32, #blocked2>
    %cst_4 = arith.constant dense<64> : tensor<32x1xi32, #blocked2>
    %cst_5 = arith.constant dense<64> : tensor<32x1xi32, #blocked1>
    %cst_6 = arith.constant dense<128> : tensor<32x1xi32, #blocked2>
    %cst_7 = arith.constant dense<128> : tensor<32x1xi32, #blocked>
    %cst_8 = arith.constant dense<128> : tensor<32x1xi32, #blocked1>
    %c64_i32 = arith.constant 64 : i32
    %c32_i32 = arith.constant 32 : i32
    %cst_9 = arith.constant dense<0.000000e+00> : tensor<32x32xf16, #blocked2>
    %cst_10 = arith.constant dense<0.000000e+00> : tensor<32x64xf16, #blocked>
    %c128_i32 = arith.constant 128 : i32
    %c0_i32 = arith.constant 0 : i32
    %cst_11 = arith.constant dense<0.000000e+00> : tensor<32x64xf32, #mma>
    %c-1_i32 = arith.constant -1 : i32
    %c1_i32 = arith.constant 1 : i32
    %c2_i32 = arith.constant 2 : i32
    %cst_12 = arith.constant dense<32> : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked2}>>
    %cst_13 = arith.constant dense<32> : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked}>>
    %0 = tt.get_program_id x : i32
    %1 = arith.muli %0, %c32_i32 : i32
    %2 = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked2}>>
    %3 = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked2}>>
    %4 = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked}>>
    %5 = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked1}>>
    %6 = tt.splat %1 : i32 -> tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked2}>>
    %7 = tt.splat %1 : i32 -> tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked1}>>
    %8 = arith.addi %6, %2 : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked2}>>
    %9 = arith.addi %7, %5 : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked1}>>
    %10 = tt.get_program_id y : i32
    %11 = arith.muli %10, %c64_i32 : i32
    %12 = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 0, parent = #blocked}>>
    %13 = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 0, parent = #mma}>>
    %14 = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 0, parent = #blocked1}>>
    %15 = tt.splat %11 : i32 -> tensor<64xi32, #ttg.slice<{dim = 0, parent = #blocked}>>
    %16 = tt.splat %11 : i32 -> tensor<64xi32, #ttg.slice<{dim = 0, parent = #mma}>>
    %17 = tt.splat %11 : i32 -> tensor<64xi32, #ttg.slice<{dim = 0, parent = #blocked1}>>
    %18 = arith.addi %15, %12 : tensor<64xi32, #ttg.slice<{dim = 0, parent = #blocked}>>
    %19 = arith.addi %16, %13 : tensor<64xi32, #ttg.slice<{dim = 0, parent = #mma}>>
    %20 = arith.addi %17, %14 : tensor<64xi32, #ttg.slice<{dim = 0, parent = #blocked1}>>
    %21 = tt.expand_dims %8 {axis = 1 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked2}>> -> tensor<32x1xi32, #blocked2>
    %22 = arith.muli %21, %cst_6 : tensor<32x1xi32, #blocked2>
    %23 = tt.splat %arg0 : !tt.ptr<f16> -> tensor<32x1x!tt.ptr<f16>, #blocked2>
    %24 = tt.addptr %23, %22 : tensor<32x1x!tt.ptr<f16>, #blocked2>, tensor<32x1xi32, #blocked2>
    %25 = tt.broadcast %24 : tensor<32x1x!tt.ptr<f16>, #blocked2> -> tensor<32x32x!tt.ptr<f16>, #blocked2>
    %26 = arith.cmpi slt, %21, %cst_4 : tensor<32x1xi32, #blocked2>
    %27 = tt.broadcast %26 : tensor<32x1xi1, #blocked2> -> tensor<32x32xi1, #blocked2>
    %28 = tt.splat %arg1 : !tt.ptr<f16> -> tensor<32x1x!tt.ptr<f16>, #blocked>
    %29 = tt.expand_dims %18 {axis = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 0, parent = #blocked}>> -> tensor<1x64xi32, #blocked>
    %30 = tt.broadcast %29 : tensor<1x64xi32, #blocked> -> tensor<32x64xi32, #blocked>
    %31 = arith.cmpi slt, %29, %cst_1 : tensor<1x64xi32, #blocked>
    %32 = tt.broadcast %31 : tensor<1x64xi1, #blocked> -> tensor<32x64xi1, #blocked>
    %33 = ttg.local_alloc {allocation.offset = 8192 : i32} : () -> !ttg.memdesc<2x32x32xf16, #shared, #smem, mutable>
    %34 = ttg.local_alloc {allocation.offset = 0 : i32} : () -> !ttg.memdesc<2x32x64xf16, #shared1, #smem, mutable>
    %35 = tt.expand_dims %3 {axis = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked2}>> -> tensor<1x32xi32, #blocked2>
    %36 = tt.broadcast %35 : tensor<1x32xi32, #blocked2> -> tensor<32x32xi32, #blocked2>
    %37 = tt.addptr %25, %36 : tensor<32x32x!tt.ptr<f16>, #blocked2>, tensor<32x32xi32, #blocked2>
    %38 = arith.cmpi slt, %35, %cst_3 : tensor<1x32xi32, #blocked2>
    %39 = tt.broadcast %38 : tensor<1x32xi1, #blocked2> -> tensor<32x32xi1, #blocked2>
    %40 = arith.andi %27, %39 : tensor<32x32xi1, #blocked2>
    %41 = ttg.memdesc_index %33[%c0_i32] : !ttg.memdesc<2x32x32xf16, #shared, #smem, mutable> -> !ttg.memdesc<32x32xf16, #shared, #smem, mutable>
    %42 = ttg.async_copy_global_to_local %37, %41 mask %40 other %cst_9 {contiguity = 8 : i32} : tensor<32x32x!tt.ptr<f16>, #blocked2> -> <32x32xf16, #shared, #smem, mutable>
    %43 = ttg.async_commit_group tokens %42
    %44 = tt.expand_dims %4 {axis = 1 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked}>> -> tensor<32x1xi32, #blocked>
    %45 = arith.muli %44, %cst_7 : tensor<32x1xi32, #blocked>
    %46 = tt.addptr %28, %45 : tensor<32x1x!tt.ptr<f16>, #blocked>, tensor<32x1xi32, #blocked>
    %47 = tt.broadcast %46 : tensor<32x1x!tt.ptr<f16>, #blocked> -> tensor<32x64x!tt.ptr<f16>, #blocked>
    %48 = tt.addptr %47, %30 : tensor<32x64x!tt.ptr<f16>, #blocked>, tensor<32x64xi32, #blocked>
    %49 = arith.cmpi slt, %44, %cst_7 : tensor<32x1xi32, #blocked>
    %50 = tt.broadcast %49 : tensor<32x1xi1, #blocked> -> tensor<32x64xi1, #blocked>
    %51 = arith.andi %50, %32 : tensor<32x64xi1, #blocked>
    %52 = ttg.memdesc_index %34[%c0_i32] : !ttg.memdesc<2x32x64xf16, #shared1, #smem, mutable> -> !ttg.memdesc<32x64xf16, #shared1, #smem, mutable>
    %53 = ttg.async_copy_global_to_local %48, %52 mask %51 other %cst_10 {contiguity = 8 : i32} : tensor<32x64x!tt.ptr<f16>, #blocked> -> <32x64xf16, #shared1, #smem, mutable>
    %54 = ttg.async_commit_group tokens %53
    %55 = arith.addi %3, %cst_12 : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked2}>>
    %56 = arith.addi %4, %cst_13 : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked}>>
    %57 = tt.expand_dims %55 {axis = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked2}>> -> tensor<1x32xi32, #blocked2>
    %58 = tt.broadcast %57 : tensor<1x32xi32, #blocked2> -> tensor<32x32xi32, #blocked2>
    %59 = tt.addptr %25, %58 : tensor<32x32x!tt.ptr<f16>, #blocked2>, tensor<32x32xi32, #blocked2>
    %60 = arith.cmpi slt, %57, %cst_3 : tensor<1x32xi32, #blocked2>
    %61 = tt.broadcast %60 : tensor<1x32xi1, #blocked2> -> tensor<32x32xi1, #blocked2>
    %62 = arith.andi %27, %61 : tensor<32x32xi1, #blocked2>
    %63 = ttg.memdesc_index %33[%c1_i32] : !ttg.memdesc<2x32x32xf16, #shared, #smem, mutable> -> !ttg.memdesc<32x32xf16, #shared, #smem, mutable>
    %64 = ttg.async_copy_global_to_local %59, %63 mask %62 other %cst_9 {contiguity = 8 : i32} : tensor<32x32x!tt.ptr<f16>, #blocked2> -> <32x32xf16, #shared, #smem, mutable>
    %65 = ttg.async_commit_group tokens %64
    %66 = tt.expand_dims %56 {axis = 1 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked}>> -> tensor<32x1xi32, #blocked>
    %67 = arith.muli %66, %cst_7 : tensor<32x1xi32, #blocked>
    %68 = tt.addptr %28, %67 : tensor<32x1x!tt.ptr<f16>, #blocked>, tensor<32x1xi32, #blocked>
    %69 = tt.broadcast %68 : tensor<32x1x!tt.ptr<f16>, #blocked> -> tensor<32x64x!tt.ptr<f16>, #blocked>
    %70 = tt.addptr %69, %30 : tensor<32x64x!tt.ptr<f16>, #blocked>, tensor<32x64xi32, #blocked>
    %71 = arith.cmpi slt, %66, %cst_7 : tensor<32x1xi32, #blocked>
    %72 = tt.broadcast %71 : tensor<32x1xi1, #blocked> -> tensor<32x64xi1, #blocked>
    %73 = arith.andi %72, %32 : tensor<32x64xi1, #blocked>
    %74 = ttg.memdesc_index %34[%c1_i32] : !ttg.memdesc<2x32x64xf16, #shared1, #smem, mutable> -> !ttg.memdesc<32x64xf16, #shared1, #smem, mutable>
    %75 = ttg.async_copy_global_to_local %70, %74 mask %73 other %cst_10 {contiguity = 8 : i32} : tensor<32x64x!tt.ptr<f16>, #blocked> -> <32x64xf16, #shared1, #smem, mutable>
    %76 = ttg.async_commit_group tokens %75
    %77 = ttg.async_wait %43, %54 {num = 2 : i32}
    %78 = ttg.memdesc_subslice %41[0, 0] : !ttg.memdesc<32x32xf16, #shared, #smem, mutable> -> !ttg.memdesc<32x16xf16, #shared, #smem, mutable, 32x32>
    %79 = ttg.local_load %78 token %77 : !ttg.memdesc<32x16xf16, #shared, #smem, mutable, 32x32> -> tensor<32x16xf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 2}>>
    %80 = ttg.memdesc_subslice %52[0, 0] : !ttg.memdesc<32x64xf16, #shared1, #smem, mutable> -> !ttg.memdesc<16x64xf16, #shared1, #smem, mutable, 32x64>
    %81 = ttg.local_load %80 token %77 : !ttg.memdesc<16x64xf16, #shared1, #smem, mutable, 32x64> -> tensor<16x64xf16, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 2}>>
    %82:13 = scf.for %arg4 = %c0_i32 to %c128_i32 step %c32_i32 iter_args(%arg5 = %cst_11, %arg6 = %c1_i32, %arg7 = %c-1_i32, %arg8 = %43, %arg9 = %65, %arg10 = %54, %arg11 = %76, %arg12 = %41, %arg13 = %52, %arg14 = %77, %arg15 = %77, %arg16 = %79, %arg17 = %81) -> (tensor<32x64xf32, #mma>, i32, i32, !ttg.async.token, !ttg.async.token, !ttg.async.token, !ttg.async.token, !ttg.memdesc<32x32xf16, #shared, #smem, mutable>, !ttg.memdesc<32x64xf16, #shared1, #smem, mutable>, !ttg.async.token, !ttg.async.token, tensor<32x16xf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 2}>>, tensor<16x64xf16, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 2}>>)  : i32 {
      %106 = arith.cmpi slt, %arg4, %c64_i32 : i32
      %107 = arith.addi %arg7, %c1_i32 : i32
      %108 = arith.cmpi sge, %107, %c2_i32 : i32
      %109 = arith.select %108, %c0_i32, %107 : i32
      %110 = ttg.async_wait %arg8, %arg10 {num = 2 : i32}
      %111 = ttg.memdesc_subslice %arg12[0, 16] : !ttg.memdesc<32x32xf16, #shared, #smem, mutable> -> !ttg.memdesc<32x16xf16, #shared, #smem, mutable, 32x32>
      %112 = ttg.local_load %111 token %arg14 : !ttg.memdesc<32x16xf16, #shared, #smem, mutable, 32x32> -> tensor<32x16xf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 2}>>
      %113 = ttg.memdesc_subslice %arg13[16, 0] : !ttg.memdesc<32x64xf16, #shared1, #smem, mutable> -> !ttg.memdesc<16x64xf16, #shared1, #smem, mutable, 32x64>
      %114 = ttg.local_load %113 token %arg15 : !ttg.memdesc<16x64xf16, #shared1, #smem, mutable, 32x64> -> tensor<16x64xf16, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 2}>>
      %115 = tt.dot %arg16, %arg17, %arg5, inputPrecision = tf32 : tensor<32x16xf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 2}>> * tensor<16x64xf16, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 2}>> -> tensor<32x64xf32, #mma>
      %116 = arith.addi %arg6, %c1_i32 : i32
      %117 = arith.cmpi sge, %116, %c2_i32 : i32
      %118 = arith.select %117, %c0_i32, %116 : i32
      %119 = arith.addi %arg4, %c64_i32 : i32
      %120 = tt.splat %119 : i32 -> tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked2}>>
      %121 = tt.splat %119 : i32 -> tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked}>>
      %122 = arith.addi %120, %3 : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked2}>>
      %123 = arith.addi %121, %4 : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked}>>
      %124 = tt.expand_dims %122 {axis = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked2}>> -> tensor<1x32xi32, #blocked2>
      %125 = tt.broadcast %124 : tensor<1x32xi32, #blocked2> -> tensor<32x32xi32, #blocked2>
      %126 = tt.addptr %25, %125 : tensor<32x32x!tt.ptr<f16>, #blocked2>, tensor<32x32xi32, #blocked2>
      %127 = arith.cmpi slt, %124, %cst_3 : tensor<1x32xi32, #blocked2>
      %128 = tt.broadcast %127 : tensor<1x32xi1, #blocked2> -> tensor<32x32xi1, #blocked2>
      %129 = arith.andi %27, %128 : tensor<32x32xi1, #blocked2>
      %130 = ttg.memdesc_index %33[%118] : !ttg.memdesc<2x32x32xf16, #shared, #smem, mutable> -> !ttg.memdesc<32x32xf16, #shared, #smem, mutable>
      %131 = tt.splat %106 : i1 -> tensor<32x32xi1, #blocked2>
      %132 = arith.andi %131, %129 : tensor<32x32xi1, #blocked2>
      %133 = ttg.async_copy_global_to_local %126, %130 mask %132 other %cst_9 {contiguity = 8 : i32} : tensor<32x32x!tt.ptr<f16>, #blocked2> -> <32x32xf16, #shared, #smem, mutable>
      %134 = ttg.async_commit_group tokens %133
      %135 = tt.expand_dims %123 {axis = 1 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked}>> -> tensor<32x1xi32, #blocked>
      %136 = arith.muli %135, %cst_7 : tensor<32x1xi32, #blocked>
      %137 = tt.addptr %28, %136 : tensor<32x1x!tt.ptr<f16>, #blocked>, tensor<32x1xi32, #blocked>
      %138 = tt.broadcast %137 : tensor<32x1x!tt.ptr<f16>, #blocked> -> tensor<32x64x!tt.ptr<f16>, #blocked>
      %139 = tt.addptr %138, %30 : tensor<32x64x!tt.ptr<f16>, #blocked>, tensor<32x64xi32, #blocked>
      %140 = arith.cmpi slt, %135, %cst_7 : tensor<32x1xi32, #blocked>
      %141 = tt.broadcast %140 : tensor<32x1xi1, #blocked> -> tensor<32x64xi1, #blocked>
      %142 = arith.andi %141, %32 : tensor<32x64xi1, #blocked>
      %143 = ttg.memdesc_index %34[%118] : !ttg.memdesc<2x32x64xf16, #shared1, #smem, mutable> -> !ttg.memdesc<32x64xf16, #shared1, #smem, mutable>
      %144 = tt.splat %106 : i1 -> tensor<32x64xi1, #blocked>
      %145 = arith.andi %144, %142 : tensor<32x64xi1, #blocked>
      %146 = ttg.async_copy_global_to_local %139, %143 mask %145 other %cst_10 {contiguity = 8 : i32} : tensor<32x64x!tt.ptr<f16>, #blocked> -> <32x64xf16, #shared1, #smem, mutable>
      %147 = ttg.async_commit_group tokens %146
      %148 = arith.addi %109, %c1_i32 : i32
      %149 = arith.cmpi sge, %148, %c2_i32 : i32
      %150 = arith.select %149, %c0_i32, %148 : i32
      %151 = ttg.memdesc_index %33[%150] : !ttg.memdesc<2x32x32xf16, #shared, #smem, mutable> -> !ttg.memdesc<32x32xf16, #shared, #smem, mutable>
      %152 = ttg.memdesc_index %34[%150] : !ttg.memdesc<2x32x64xf16, #shared1, #smem, mutable> -> !ttg.memdesc<32x64xf16, #shared1, #smem, mutable>
      %153 = ttg.async_wait %arg9, %arg11 {num = 2 : i32}
      %154 = ttg.async_wait %arg9, %arg11 {num = 2 : i32}
      %155 = ttg.memdesc_subslice %151[0, 0] : !ttg.memdesc<32x32xf16, #shared, #smem, mutable> -> !ttg.memdesc<32x16xf16, #shared, #smem, mutable, 32x32>
      %156 = ttg.local_load %155 token %153 : !ttg.memdesc<32x16xf16, #shared, #smem, mutable, 32x32> -> tensor<32x16xf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 2}>>
      %157 = ttg.memdesc_subslice %152[0, 0] : !ttg.memdesc<32x64xf16, #shared1, #smem, mutable> -> !ttg.memdesc<16x64xf16, #shared1, #smem, mutable, 32x64>
      %158 = ttg.local_load %157 token %154 : !ttg.memdesc<16x64xf16, #shared1, #smem, mutable, 32x64> -> tensor<16x64xf16, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 2}>>
      %159 = tt.dot %112, %114, %115, inputPrecision = tf32 : tensor<32x16xf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 2}>> * tensor<16x64xf16, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 2}>> -> tensor<32x64xf32, #mma>
      scf.yield %159, %118, %109, %arg9, %134, %arg11, %147, %151, %152, %153, %154, %156, %158 : tensor<32x64xf32, #mma>, i32, i32, !ttg.async.token, !ttg.async.token, !ttg.async.token, !ttg.async.token, !ttg.memdesc<32x32xf16, #shared, #smem, mutable>, !ttg.memdesc<32x64xf16, #shared1, #smem, mutable>, !ttg.async.token, !ttg.async.token, tensor<32x16xf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 2}>>, tensor<16x64xf16, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 2}>>
    }
    %83 = ttg.async_wait {num = 0 : i32}
    ttg.local_dealloc %34 : !ttg.memdesc<2x32x64xf16, #shared1, #smem, mutable>
    ttg.local_dealloc %33 : !ttg.memdesc<2x32x32xf16, #shared, #smem, mutable>
    %84 = tt.splat %arg2 : !tt.ptr<f32> -> tensor<64x!tt.ptr<f32>, #ttg.slice<{dim = 0, parent = #mma}>>
    %85 = tt.addptr %84, %19 : tensor<64x!tt.ptr<f32>, #ttg.slice<{dim = 0, parent = #mma}>>, tensor<64xi32, #ttg.slice<{dim = 0, parent = #mma}>>
    %86 = arith.cmpi slt, %19, %cst_0 : tensor<64xi32, #ttg.slice<{dim = 0, parent = #mma}>>
    %87 = tt.load %85, %86, %cst : tensor<64x!tt.ptr<f32>, #ttg.slice<{dim = 0, parent = #mma}>>
    %88 = tt.expand_dims %87 {axis = 0 : i32} : tensor<64xf32, #ttg.slice<{dim = 0, parent = #mma}>> -> tensor<1x64xf32, #mma>
    %89 = tt.broadcast %88 : tensor<1x64xf32, #mma> -> tensor<32x64xf32, #mma>
    %90 = arith.addf %82#0, %89 : tensor<32x64xf32, #mma>
    %91 = arith.maxnumf %90, %cst_11 : tensor<32x64xf32, #mma>
    %92 = tt.expand_dims %9 {axis = 1 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked1}>> -> tensor<32x1xi32, #blocked1>
    %93 = arith.muli %92, %cst_8 : tensor<32x1xi32, #blocked1>
    %94 = tt.splat %arg3 : !tt.ptr<f32> -> tensor<32x1x!tt.ptr<f32>, #blocked1>
    %95 = tt.addptr %94, %93 : tensor<32x1x!tt.ptr<f32>, #blocked1>, tensor<32x1xi32, #blocked1>
    %96 = tt.expand_dims %20 {axis = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 0, parent = #blocked1}>> -> tensor<1x64xi32, #blocked1>
    %97 = tt.broadcast %95 : tensor<32x1x!tt.ptr<f32>, #blocked1> -> tensor<32x64x!tt.ptr<f32>, #blocked1>
    %98 = tt.broadcast %96 : tensor<1x64xi32, #blocked1> -> tensor<32x64xi32, #blocked1>
    %99 = tt.addptr %97, %98 : tensor<32x64x!tt.ptr<f32>, #blocked1>, tensor<32x64xi32, #blocked1>
    %100 = arith.cmpi slt, %92, %cst_5 : tensor<32x1xi32, #blocked1>
    %101 = arith.cmpi slt, %96, %cst_2 : tensor<1x64xi32, #blocked1>
    %102 = tt.broadcast %100 : tensor<32x1xi1, #blocked1> -> tensor<32x64xi1, #blocked1>
    %103 = tt.broadcast %101 : tensor<1x64xi1, #blocked1> -> tensor<32x64xi1, #blocked1>
    %104 = arith.andi %102, %103 : tensor<32x64xi1, #blocked1>
    %105 = ttg.convert_layout %91 {allocation.offset = 0 : i32} : tensor<32x64xf32, #mma> -> tensor<32x64xf32, #blocked1>
    tt.store %99, %105, %104 : tensor<32x64x!tt.ptr<f32>, #blocked1>
    tt.return
  }
}

