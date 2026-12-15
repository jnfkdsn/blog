#blocked = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [2, 16], warpsPerCTA = [4, 1], order = [1, 0]}>
#blocked1 = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [8, 4], warpsPerCTA = [4, 1], order = [1, 0]}>
#blocked2 = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [1, 32], warpsPerCTA = [4, 1], order = [1, 0]}>
#mma = #ttg.nvidia_mma<{versionMajor = 2, versionMinor = 0, warpsPerCTA = [1, 4], instrShape = [16, 8]}>
#shared = #ttg.swizzled_shared<{vec = 8, perPhase = 2, maxPhase = 4, order = [1, 0]}>
#shared1 = #ttg.swizzled_shared<{vec = 8, perPhase = 1, maxPhase = 8, order = [1, 0]}>
#smem = #ttg.shared_memory
module attributes {ttg.maxnreg = 64 : i32, "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.shared = 24576 : i32, ttg.target = "cuda:89", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @matmul(%arg0: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %arg1: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %arg2: !tt.ptr<f32> {tt.divisibility = 16 : i32}, %arg3: !tt.ptr<f32> {tt.divisibility = 16 : i32}) attributes {noinline = false} {
    %cst = arith.constant dense<0.000000e+00> : tensor<64x128xf32, #mma>
    %cst_0 = arith.constant dense<0.000000e+00> : tensor<32x128xf16, #blocked>
    %cst_1 = arith.constant dense<0.000000e+00> : tensor<64x32xf16, #blocked1>
    %c64_i32 = arith.constant 64 : i32
    %c128_i32 = arith.constant 128 : i32
    %c32_i32 = arith.constant 32 : i32
    %c0_i32 = arith.constant 0 : i32
    %cst_2 = arith.constant dense<128> : tensor<1x128xi32, #blocked>
    %cst_3 = arith.constant dense<128> : tensor<1x128xi32, #blocked2>
    %cst_4 = arith.constant dense<128> : tensor<32x1xi32, #blocked>
    %cst_5 = arith.constant dense<128> : tensor<1x32xi32, #blocked1>
    %cst_6 = arith.constant dense<64> : tensor<64x1xi32, #blocked1>
    %cst_7 = arith.constant dense<64> : tensor<64x1xi32, #blocked2>
    %cst_8 = arith.constant dense<128> : tensor<64x1xi32, #blocked1>
    %cst_9 = arith.constant dense<128> : tensor<64x1xi32, #blocked2>
    %c-1_i32 = arith.constant -1 : i32
    %c1_i32 = arith.constant 1 : i32
    %c2_i32 = arith.constant 2 : i32
    %cst_10 = arith.constant dense<32> : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked1}>>
    %cst_11 = arith.constant dense<32> : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked}>>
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
    %19 = arith.muli %18, %cst_8 : tensor<64x1xi32, #blocked1>
    %20 = tt.splat %arg0 : !tt.ptr<f16> -> tensor<64x1x!tt.ptr<f16>, #blocked1>
    %21 = tt.addptr %20, %19 : tensor<64x1x!tt.ptr<f16>, #blocked1>, tensor<64x1xi32, #blocked1>
    %22 = tt.broadcast %21 : tensor<64x1x!tt.ptr<f16>, #blocked1> -> tensor<64x32x!tt.ptr<f16>, #blocked1>
    %23 = arith.cmpi slt, %18, %cst_6 : tensor<64x1xi32, #blocked1>
    %24 = tt.broadcast %23 : tensor<64x1xi1, #blocked1> -> tensor<64x32xi1, #blocked1>
    %25 = tt.splat %arg1 : !tt.ptr<f16> -> tensor<32x1x!tt.ptr<f16>, #blocked>
    %26 = tt.expand_dims %14 {axis = 0 : i32} : tensor<128xi32, #ttg.slice<{dim = 0, parent = #blocked}>> -> tensor<1x128xi32, #blocked>
    %27 = tt.broadcast %26 : tensor<1x128xi32, #blocked> -> tensor<32x128xi32, #blocked>
    %28 = arith.cmpi slt, %26, %cst_2 : tensor<1x128xi32, #blocked>
    %29 = tt.broadcast %28 : tensor<1x128xi1, #blocked> -> tensor<32x128xi1, #blocked>
    %30 = ttg.local_alloc {allocation.offset = 16384 : i32} : () -> !ttg.memdesc<2x64x32xf16, #shared, #smem, mutable>
    %31 = ttg.local_alloc {allocation.offset = 0 : i32} : () -> !ttg.memdesc<2x32x128xf16, #shared1, #smem, mutable>
    %32 = tt.expand_dims %16 {axis = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked1}>> -> tensor<1x32xi32, #blocked1>
    %33 = tt.broadcast %32 : tensor<1x32xi32, #blocked1> -> tensor<64x32xi32, #blocked1>
    %34 = tt.addptr %22, %33 : tensor<64x32x!tt.ptr<f16>, #blocked1>, tensor<64x32xi32, #blocked1>
    %35 = arith.cmpi slt, %32, %cst_5 : tensor<1x32xi32, #blocked1>
    %36 = tt.broadcast %35 : tensor<1x32xi1, #blocked1> -> tensor<64x32xi1, #blocked1>
    %37 = arith.andi %24, %36 : tensor<64x32xi1, #blocked1>
    %38 = ttg.memdesc_index %30[%c0_i32] : !ttg.memdesc<2x64x32xf16, #shared, #smem, mutable> -> !ttg.memdesc<64x32xf16, #shared, #smem, mutable>
    %39 = ttg.async_copy_global_to_local %34, %38 mask %37 other %cst_1 {contiguity = 8 : i32} : tensor<64x32x!tt.ptr<f16>, #blocked1> -> <64x32xf16, #shared, #smem, mutable>
    %40 = ttg.async_commit_group tokens %39
    %41 = tt.expand_dims %17 {axis = 1 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked}>> -> tensor<32x1xi32, #blocked>
    %42 = arith.muli %41, %cst_4 : tensor<32x1xi32, #blocked>
    %43 = tt.addptr %25, %42 : tensor<32x1x!tt.ptr<f16>, #blocked>, tensor<32x1xi32, #blocked>
    %44 = tt.broadcast %43 : tensor<32x1x!tt.ptr<f16>, #blocked> -> tensor<32x128x!tt.ptr<f16>, #blocked>
    %45 = tt.addptr %44, %27 : tensor<32x128x!tt.ptr<f16>, #blocked>, tensor<32x128xi32, #blocked>
    %46 = arith.cmpi slt, %41, %cst_4 : tensor<32x1xi32, #blocked>
    %47 = tt.broadcast %46 : tensor<32x1xi1, #blocked> -> tensor<32x128xi1, #blocked>
    %48 = arith.andi %47, %29 : tensor<32x128xi1, #blocked>
    %49 = ttg.memdesc_index %31[%c0_i32] : !ttg.memdesc<2x32x128xf16, #shared1, #smem, mutable> -> !ttg.memdesc<32x128xf16, #shared1, #smem, mutable>
    %50 = ttg.async_copy_global_to_local %45, %49 mask %48 other %cst_0 {contiguity = 8 : i32} : tensor<32x128x!tt.ptr<f16>, #blocked> -> <32x128xf16, #shared1, #smem, mutable>
    %51 = ttg.async_commit_group tokens %50
    %52 = arith.addi %16, %cst_10 : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked1}>>
    %53 = arith.addi %17, %cst_11 : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked}>>
    %54 = tt.expand_dims %52 {axis = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked1}>> -> tensor<1x32xi32, #blocked1>
    %55 = tt.broadcast %54 : tensor<1x32xi32, #blocked1> -> tensor<64x32xi32, #blocked1>
    %56 = tt.addptr %22, %55 : tensor<64x32x!tt.ptr<f16>, #blocked1>, tensor<64x32xi32, #blocked1>
    %57 = arith.cmpi slt, %54, %cst_5 : tensor<1x32xi32, #blocked1>
    %58 = tt.broadcast %57 : tensor<1x32xi1, #blocked1> -> tensor<64x32xi1, #blocked1>
    %59 = arith.andi %24, %58 : tensor<64x32xi1, #blocked1>
    %60 = ttg.memdesc_index %30[%c1_i32] : !ttg.memdesc<2x64x32xf16, #shared, #smem, mutable> -> !ttg.memdesc<64x32xf16, #shared, #smem, mutable>
    %61 = ttg.async_copy_global_to_local %56, %60 mask %59 other %cst_1 {contiguity = 8 : i32} : tensor<64x32x!tt.ptr<f16>, #blocked1> -> <64x32xf16, #shared, #smem, mutable>
    %62 = ttg.async_commit_group tokens %61
    %63 = tt.expand_dims %53 {axis = 1 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked}>> -> tensor<32x1xi32, #blocked>
    %64 = arith.muli %63, %cst_4 : tensor<32x1xi32, #blocked>
    %65 = tt.addptr %25, %64 : tensor<32x1x!tt.ptr<f16>, #blocked>, tensor<32x1xi32, #blocked>
    %66 = tt.broadcast %65 : tensor<32x1x!tt.ptr<f16>, #blocked> -> tensor<32x128x!tt.ptr<f16>, #blocked>
    %67 = tt.addptr %66, %27 : tensor<32x128x!tt.ptr<f16>, #blocked>, tensor<32x128xi32, #blocked>
    %68 = arith.cmpi slt, %63, %cst_4 : tensor<32x1xi32, #blocked>
    %69 = tt.broadcast %68 : tensor<32x1xi1, #blocked> -> tensor<32x128xi1, #blocked>
    %70 = arith.andi %69, %29 : tensor<32x128xi1, #blocked>
    %71 = ttg.memdesc_index %31[%c1_i32] : !ttg.memdesc<2x32x128xf16, #shared1, #smem, mutable> -> !ttg.memdesc<32x128xf16, #shared1, #smem, mutable>
    %72 = ttg.async_copy_global_to_local %67, %71 mask %70 other %cst_0 {contiguity = 8 : i32} : tensor<32x128x!tt.ptr<f16>, #blocked> -> <32x128xf16, #shared1, #smem, mutable>
    %73 = ttg.async_commit_group tokens %72
    %74 = ttg.async_wait %40, %51 {num = 2 : i32}
    %75 = ttg.memdesc_subslice %38[0, 0] : !ttg.memdesc<64x32xf16, #shared, #smem, mutable> -> !ttg.memdesc<64x16xf16, #shared, #smem, mutable, 64x32>
    %76 = ttg.local_load %75 token %74 : !ttg.memdesc<64x16xf16, #shared, #smem, mutable, 64x32> -> tensor<64x16xf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 2}>>
    %77 = ttg.memdesc_subslice %49[0, 0] : !ttg.memdesc<32x128xf16, #shared1, #smem, mutable> -> !ttg.memdesc<16x128xf16, #shared1, #smem, mutable, 32x128>
    %78 = ttg.local_load %77 token %74 : !ttg.memdesc<16x128xf16, #shared1, #smem, mutable, 32x128> -> tensor<16x128xf16, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 2}>>
    %79:13 = scf.for %arg4 = %c0_i32 to %c128_i32 step %c32_i32 iter_args(%arg5 = %cst, %arg6 = %c1_i32, %arg7 = %c-1_i32, %arg8 = %40, %arg9 = %62, %arg10 = %51, %arg11 = %73, %arg12 = %38, %arg13 = %49, %arg14 = %74, %arg15 = %74, %arg16 = %76, %arg17 = %78) -> (tensor<64x128xf32, #mma>, i32, i32, !ttg.async.token, !ttg.async.token, !ttg.async.token, !ttg.async.token, !ttg.memdesc<64x32xf16, #shared, #smem, mutable>, !ttg.memdesc<32x128xf16, #shared1, #smem, mutable>, !ttg.async.token, !ttg.async.token, tensor<64x16xf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 2}>>, tensor<16x128xf16, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 2}>>)  : i32 {
      %95 = arith.cmpi slt, %arg4, %c64_i32 : i32
      %96 = arith.addi %arg7, %c1_i32 : i32
      %97 = arith.cmpi sge, %96, %c2_i32 : i32
      %98 = arith.select %97, %c0_i32, %96 : i32
      %99 = ttg.async_wait %arg8, %arg10 {num = 2 : i32}
      %100 = ttg.memdesc_subslice %arg12[0, 16] : !ttg.memdesc<64x32xf16, #shared, #smem, mutable> -> !ttg.memdesc<64x16xf16, #shared, #smem, mutable, 64x32>
      %101 = ttg.local_load %100 token %arg14 : !ttg.memdesc<64x16xf16, #shared, #smem, mutable, 64x32> -> tensor<64x16xf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 2}>>
      %102 = ttg.memdesc_subslice %arg13[16, 0] : !ttg.memdesc<32x128xf16, #shared1, #smem, mutable> -> !ttg.memdesc<16x128xf16, #shared1, #smem, mutable, 32x128>
      %103 = ttg.local_load %102 token %arg15 : !ttg.memdesc<16x128xf16, #shared1, #smem, mutable, 32x128> -> tensor<16x128xf16, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 2}>>
      %104 = tt.dot %arg16, %arg17, %arg5, inputPrecision = tf32 : tensor<64x16xf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 2}>> * tensor<16x128xf16, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 2}>> -> tensor<64x128xf32, #mma>
      %105 = arith.addi %arg6, %c1_i32 : i32
      %106 = arith.cmpi sge, %105, %c2_i32 : i32
      %107 = arith.select %106, %c0_i32, %105 : i32
      %108 = arith.addi %arg4, %c64_i32 : i32
      %109 = tt.splat %108 : i32 -> tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked1}>>
      %110 = tt.splat %108 : i32 -> tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked}>>
      %111 = arith.addi %109, %16 : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked1}>>
      %112 = arith.addi %110, %17 : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked}>>
      %113 = tt.expand_dims %111 {axis = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked1}>> -> tensor<1x32xi32, #blocked1>
      %114 = tt.broadcast %113 : tensor<1x32xi32, #blocked1> -> tensor<64x32xi32, #blocked1>
      %115 = tt.addptr %22, %114 : tensor<64x32x!tt.ptr<f16>, #blocked1>, tensor<64x32xi32, #blocked1>
      %116 = arith.cmpi slt, %113, %cst_5 : tensor<1x32xi32, #blocked1>
      %117 = tt.broadcast %116 : tensor<1x32xi1, #blocked1> -> tensor<64x32xi1, #blocked1>
      %118 = arith.andi %24, %117 : tensor<64x32xi1, #blocked1>
      %119 = ttg.memdesc_index %30[%107] : !ttg.memdesc<2x64x32xf16, #shared, #smem, mutable> -> !ttg.memdesc<64x32xf16, #shared, #smem, mutable>
      %120 = tt.splat %95 : i1 -> tensor<64x32xi1, #blocked1>
      %121 = arith.andi %120, %118 : tensor<64x32xi1, #blocked1>
      %122 = ttg.async_copy_global_to_local %115, %119 mask %121 other %cst_1 {contiguity = 8 : i32} : tensor<64x32x!tt.ptr<f16>, #blocked1> -> <64x32xf16, #shared, #smem, mutable>
      %123 = ttg.async_commit_group tokens %122
      %124 = tt.expand_dims %112 {axis = 1 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked}>> -> tensor<32x1xi32, #blocked>
      %125 = arith.muli %124, %cst_4 : tensor<32x1xi32, #blocked>
      %126 = tt.addptr %25, %125 : tensor<32x1x!tt.ptr<f16>, #blocked>, tensor<32x1xi32, #blocked>
      %127 = tt.broadcast %126 : tensor<32x1x!tt.ptr<f16>, #blocked> -> tensor<32x128x!tt.ptr<f16>, #blocked>
      %128 = tt.addptr %127, %27 : tensor<32x128x!tt.ptr<f16>, #blocked>, tensor<32x128xi32, #blocked>
      %129 = arith.cmpi slt, %124, %cst_4 : tensor<32x1xi32, #blocked>
      %130 = tt.broadcast %129 : tensor<32x1xi1, #blocked> -> tensor<32x128xi1, #blocked>
      %131 = arith.andi %130, %29 : tensor<32x128xi1, #blocked>
      %132 = ttg.memdesc_index %31[%107] : !ttg.memdesc<2x32x128xf16, #shared1, #smem, mutable> -> !ttg.memdesc<32x128xf16, #shared1, #smem, mutable>
      %133 = tt.splat %95 : i1 -> tensor<32x128xi1, #blocked>
      %134 = arith.andi %133, %131 : tensor<32x128xi1, #blocked>
      %135 = ttg.async_copy_global_to_local %128, %132 mask %134 other %cst_0 {contiguity = 8 : i32} : tensor<32x128x!tt.ptr<f16>, #blocked> -> <32x128xf16, #shared1, #smem, mutable>
      %136 = ttg.async_commit_group tokens %135
      %137 = arith.addi %98, %c1_i32 : i32
      %138 = arith.cmpi sge, %137, %c2_i32 : i32
      %139 = arith.select %138, %c0_i32, %137 : i32
      %140 = ttg.memdesc_index %30[%139] : !ttg.memdesc<2x64x32xf16, #shared, #smem, mutable> -> !ttg.memdesc<64x32xf16, #shared, #smem, mutable>
      %141 = ttg.memdesc_index %31[%139] : !ttg.memdesc<2x32x128xf16, #shared1, #smem, mutable> -> !ttg.memdesc<32x128xf16, #shared1, #smem, mutable>
      %142 = ttg.async_wait %arg9, %arg11 {num = 2 : i32}
      %143 = ttg.async_wait %arg9, %arg11 {num = 2 : i32}
      %144 = ttg.memdesc_subslice %140[0, 0] : !ttg.memdesc<64x32xf16, #shared, #smem, mutable> -> !ttg.memdesc<64x16xf16, #shared, #smem, mutable, 64x32>
      %145 = ttg.local_load %144 token %142 : !ttg.memdesc<64x16xf16, #shared, #smem, mutable, 64x32> -> tensor<64x16xf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 2}>>
      %146 = ttg.memdesc_subslice %141[0, 0] : !ttg.memdesc<32x128xf16, #shared1, #smem, mutable> -> !ttg.memdesc<16x128xf16, #shared1, #smem, mutable, 32x128>
      %147 = ttg.local_load %146 token %143 : !ttg.memdesc<16x128xf16, #shared1, #smem, mutable, 32x128> -> tensor<16x128xf16, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 2}>>
      %148 = tt.dot %101, %103, %104, inputPrecision = tf32 : tensor<64x16xf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 2}>> * tensor<16x128xf16, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 2}>> -> tensor<64x128xf32, #mma>
      scf.yield %148, %107, %98, %arg9, %123, %arg11, %136, %140, %141, %142, %143, %145, %147 : tensor<64x128xf32, #mma>, i32, i32, !ttg.async.token, !ttg.async.token, !ttg.async.token, !ttg.async.token, !ttg.memdesc<64x32xf16, #shared, #smem, mutable>, !ttg.memdesc<32x128xf16, #shared1, #smem, mutable>, !ttg.async.token, !ttg.async.token, tensor<64x16xf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 2}>>, tensor<16x128xf16, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 2}>>
    }
    %80 = ttg.async_wait {num = 0 : i32}
    ttg.local_dealloc %31 : !ttg.memdesc<2x32x128xf16, #shared1, #smem, mutable>
    ttg.local_dealloc %30 : !ttg.memdesc<2x64x32xf16, #shared, #smem, mutable>
    %81 = tt.expand_dims %7 {axis = 1 : i32} : tensor<64xi32, #ttg.slice<{dim = 1, parent = #blocked2}>> -> tensor<64x1xi32, #blocked2>
    %82 = arith.muli %81, %cst_9 : tensor<64x1xi32, #blocked2>
    %83 = tt.splat %arg3 : !tt.ptr<f32> -> tensor<64x1x!tt.ptr<f32>, #blocked2>
    %84 = tt.addptr %83, %82 : tensor<64x1x!tt.ptr<f32>, #blocked2>, tensor<64x1xi32, #blocked2>
    %85 = tt.expand_dims %15 {axis = 0 : i32} : tensor<128xi32, #ttg.slice<{dim = 0, parent = #blocked2}>> -> tensor<1x128xi32, #blocked2>
    %86 = tt.broadcast %84 : tensor<64x1x!tt.ptr<f32>, #blocked2> -> tensor<64x128x!tt.ptr<f32>, #blocked2>
    %87 = tt.broadcast %85 : tensor<1x128xi32, #blocked2> -> tensor<64x128xi32, #blocked2>
    %88 = tt.addptr %86, %87 : tensor<64x128x!tt.ptr<f32>, #blocked2>, tensor<64x128xi32, #blocked2>
    %89 = arith.cmpi slt, %81, %cst_7 : tensor<64x1xi32, #blocked2>
    %90 = arith.cmpi slt, %85, %cst_3 : tensor<1x128xi32, #blocked2>
    %91 = tt.broadcast %89 : tensor<64x1xi1, #blocked2> -> tensor<64x128xi1, #blocked2>
    %92 = tt.broadcast %90 : tensor<1x128xi1, #blocked2> -> tensor<64x128xi1, #blocked2>
    %93 = arith.andi %91, %92 : tensor<64x128xi1, #blocked2>
    %94 = ttg.convert_layout %79#0 {allocation.offset = 0 : i32} : tensor<64x128xf32, #mma> -> tensor<64x128xf32, #blocked2>
    tt.store %88, %94, %93 : tensor<64x128x!tt.ptr<f32>, #blocked2>
    tt.return
  }
}

