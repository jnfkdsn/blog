#blocked = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [8, 4], warpsPerCTA = [4, 1], order = [1, 0]}>
#blocked1 = #ttg.blocked<{sizePerThread = [8, 1], threadsPerWarp = [4, 8], warpsPerCTA = [1, 4], order = [0, 1]}>
#blocked2 = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [4, 8], warpsPerCTA = [4, 1], order = [1, 0]}>
#mma = #ttg.nvidia_mma<{versionMajor = 2, versionMinor = 0, warpsPerCTA = [1, 4], instrShape = [16, 8]}>
#shared = #ttg.swizzled_shared<{vec = 8, perPhase = 2, maxPhase = 4, order = [0, 1]}>
#shared1 = #ttg.swizzled_shared<{vec = 8, perPhase = 2, maxPhase = 4, order = [1, 0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:89", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @attention(%arg0: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %arg1: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %arg2: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %arg3: !tt.ptr<f32> {tt.divisibility = 16 : i32}) attributes {noinline = false} {
    %cst = arith.constant dense<64> : tensor<64xi32, #ttg.slice<{dim = 1, parent = #blocked}>>
    %cst_0 = arith.constant dense<64> : tensor<64xi32, #ttg.slice<{dim = 0, parent = #blocked1}>>
    %c2_i32 = arith.constant 2 : i32
    %c1_i32 = arith.constant 1 : i32
    %c-1_i32 = arith.constant -1 : i32
    %cst_1 = arith.constant dense<0xFF800000> : tensor<16x64xf32, #mma>
    %cst_2 = arith.constant dense<0.255034864> : tensor<16x64xf32, #mma>
    %cst_3 = arith.constant dense<0.000000e+00> : tensor<16x32xf32, #mma>
    %cst_4 = arith.constant dense<0.000000e+00> : tensor<16xf32, #ttg.slice<{dim = 1, parent = #mma}>>
    %cst_5 = arith.constant dense<0xFF800000> : tensor<16xf32, #ttg.slice<{dim = 1, parent = #mma}>>
    %c0_i32 = arith.constant 0 : i32
    %c128_i32 = arith.constant 128 : i32
    %c64_i32 = arith.constant 64 : i32
    %cst_6 = arith.constant dense<0.000000e+00> : tensor<64x32xf16, #blocked>
    %cst_7 = arith.constant dense<0.000000e+00> : tensor<32x64xf16, #blocked1>
    %cst_8 = arith.constant dense<0.000000e+00> : tensor<16x32xf16, #blocked2>
    %c16_i32 = arith.constant 16 : i32
    %cst_9 = arith.constant dense<32> : tensor<16x1xi32, #blocked2>
    %cst_10 = arith.constant dense<128> : tensor<16x1xi32, #blocked2>
    %cst_11 = arith.constant dense<32> : tensor<1x64xi32, #blocked1>
    %cst_12 = arith.constant dense<128> : tensor<1x64xi32, #blocked1>
    %cst_13 = arith.constant dense<0.000000e+00> : tensor<16x64xf32, #mma>
    %cst_14 = arith.constant dense<32> : tensor<64x1xi32, #blocked>
    %cst_15 = arith.constant dense<128> : tensor<64x1xi32, #blocked>
    %cst_16 = arith.constant dense<128> : tensor<1x64xi32, #mma>
    %0 = tt.get_program_id x : i32
    %1 = arith.muli %0, %c16_i32 : i32
    %2 = tt.make_range {end = 16 : i32, start = 0 : i32} : tensor<16xi32, #ttg.slice<{dim = 1, parent = #blocked2}>>
    %3 = tt.splat %1 : i32 -> tensor<16xi32, #ttg.slice<{dim = 1, parent = #blocked2}>>
    %4 = arith.addi %3, %2 : tensor<16xi32, #ttg.slice<{dim = 1, parent = #blocked2}>>
    %5 = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 0, parent = #blocked1}>>
    %6 = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 0, parent = #mma}>>
    %7 = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 1, parent = #blocked}>>
    %8 = tt.expand_dims %4 {axis = 1 : i32} : tensor<16xi32, #ttg.slice<{dim = 1, parent = #blocked2}>> -> tensor<16x1xi32, #blocked2>
    %9 = arith.muli %8, %cst_9 : tensor<16x1xi32, #blocked2>
    %10 = tt.splat %arg0 : !tt.ptr<f16> -> tensor<16x1x!tt.ptr<f16>, #blocked2>
    %11 = tt.addptr %10, %9 : tensor<16x1x!tt.ptr<f16>, #blocked2>, tensor<16x1xi32, #blocked2>
    %12 = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked2}>>
    %13 = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked}>>
    %14 = tt.expand_dims %12 {axis = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked2}>> -> tensor<1x32xi32, #blocked2>
    %15 = tt.expand_dims %13 {axis = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked}>> -> tensor<1x32xi32, #blocked>
    %16 = tt.broadcast %11 : tensor<16x1x!tt.ptr<f16>, #blocked2> -> tensor<16x32x!tt.ptr<f16>, #blocked2>
    %17 = tt.broadcast %14 : tensor<1x32xi32, #blocked2> -> tensor<16x32xi32, #blocked2>
    %18 = tt.addptr %16, %17 : tensor<16x32x!tt.ptr<f16>, #blocked2>, tensor<16x32xi32, #blocked2>
    %19 = arith.cmpi slt, %8, %cst_10 : tensor<16x1xi32, #blocked2>
    %20 = tt.broadcast %19 : tensor<16x1xi1, #blocked2> -> tensor<16x32xi1, #blocked2>
    %21 = tt.load %18, %20, %cst_8 : tensor<16x32x!tt.ptr<f16>, #blocked2>
    %22 = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked1}>>
    %23 = tt.expand_dims %22 {axis = 1 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked1}>> -> tensor<32x1xi32, #blocked1>
    %24 = tt.splat %arg1 : !tt.ptr<f16> -> tensor<32x1x!tt.ptr<f16>, #blocked1>
    %25 = tt.addptr %24, %23 : tensor<32x1x!tt.ptr<f16>, #blocked1>, tensor<32x1xi32, #blocked1>
    %26 = tt.broadcast %25 : tensor<32x1x!tt.ptr<f16>, #blocked1> -> tensor<32x64x!tt.ptr<f16>, #blocked1>
    %27 = ttg.convert_layout %21 : tensor<16x32xf16, #blocked2> -> tensor<16x32xf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 2}>>
    %28 = tt.splat %arg2 : !tt.ptr<f16> -> tensor<64x1x!tt.ptr<f16>, #blocked>
    %29 = tt.broadcast %15 : tensor<1x32xi32, #blocked> -> tensor<64x32xi32, #blocked>
    %30 = ttg.local_alloc : () -> !ttg.memdesc<2x32x64xf16, #shared, #smem, mutable>
    %31 = ttg.local_alloc : () -> !ttg.memdesc<2x64x32xf16, #shared1, #smem, mutable>
    %32 = tt.expand_dims %5 {axis = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 0, parent = #blocked1}>> -> tensor<1x64xi32, #blocked1>
    %33 = arith.muli %32, %cst_11 : tensor<1x64xi32, #blocked1>
    %34 = tt.broadcast %33 : tensor<1x64xi32, #blocked1> -> tensor<32x64xi32, #blocked1>
    %35 = tt.addptr %26, %34 : tensor<32x64x!tt.ptr<f16>, #blocked1>, tensor<32x64xi32, #blocked1>
    %36 = arith.cmpi slt, %32, %cst_12 : tensor<1x64xi32, #blocked1>
    %37 = tt.broadcast %36 : tensor<1x64xi1, #blocked1> -> tensor<32x64xi1, #blocked1>
    %38 = ttg.memdesc_index %30[%c0_i32] : !ttg.memdesc<2x32x64xf16, #shared, #smem, mutable> -> !ttg.memdesc<32x64xf16, #shared, #smem, mutable>
    %39 = ttg.async_copy_global_to_local %35, %38 mask %37 other %cst_7 {contiguity = 8 : i32} : tensor<32x64x!tt.ptr<f16>, #blocked1> -> <32x64xf16, #shared, #smem, mutable>
    %40 = ttg.async_commit_group tokens %39
    %41 = tt.expand_dims %7 {axis = 1 : i32} : tensor<64xi32, #ttg.slice<{dim = 1, parent = #blocked}>> -> tensor<64x1xi32, #blocked>
    %42 = arith.muli %41, %cst_14 : tensor<64x1xi32, #blocked>
    %43 = tt.addptr %28, %42 : tensor<64x1x!tt.ptr<f16>, #blocked>, tensor<64x1xi32, #blocked>
    %44 = tt.broadcast %43 : tensor<64x1x!tt.ptr<f16>, #blocked> -> tensor<64x32x!tt.ptr<f16>, #blocked>
    %45 = tt.addptr %44, %29 : tensor<64x32x!tt.ptr<f16>, #blocked>, tensor<64x32xi32, #blocked>
    %46 = arith.cmpi slt, %41, %cst_15 : tensor<64x1xi32, #blocked>
    %47 = tt.broadcast %46 : tensor<64x1xi1, #blocked> -> tensor<64x32xi1, #blocked>
    %48 = ttg.memdesc_index %31[%c0_i32] : !ttg.memdesc<2x64x32xf16, #shared1, #smem, mutable> -> !ttg.memdesc<64x32xf16, #shared1, #smem, mutable>
    %49 = ttg.async_copy_global_to_local %45, %48 mask %47 other %cst_6 {contiguity = 8 : i32} : tensor<64x32x!tt.ptr<f16>, #blocked> -> <64x32xf16, #shared1, #smem, mutable>
    %50 = ttg.async_commit_group tokens %49
    %51 = arith.addi %5, %cst_0 : tensor<64xi32, #ttg.slice<{dim = 0, parent = #blocked1}>>
    %52 = arith.addi %7, %cst : tensor<64xi32, #ttg.slice<{dim = 1, parent = #blocked}>>
    %53 = tt.expand_dims %51 {axis = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 0, parent = #blocked1}>> -> tensor<1x64xi32, #blocked1>
    %54 = arith.muli %53, %cst_11 : tensor<1x64xi32, #blocked1>
    %55 = tt.broadcast %54 : tensor<1x64xi32, #blocked1> -> tensor<32x64xi32, #blocked1>
    %56 = tt.addptr %26, %55 : tensor<32x64x!tt.ptr<f16>, #blocked1>, tensor<32x64xi32, #blocked1>
    %57 = arith.cmpi slt, %53, %cst_12 : tensor<1x64xi32, #blocked1>
    %58 = tt.broadcast %57 : tensor<1x64xi1, #blocked1> -> tensor<32x64xi1, #blocked1>
    %59 = ttg.memdesc_index %30[%c1_i32] : !ttg.memdesc<2x32x64xf16, #shared, #smem, mutable> -> !ttg.memdesc<32x64xf16, #shared, #smem, mutable>
    %60 = ttg.async_copy_global_to_local %56, %59 mask %58 other %cst_7 {contiguity = 8 : i32} : tensor<32x64x!tt.ptr<f16>, #blocked1> -> <32x64xf16, #shared, #smem, mutable>
    %61 = ttg.async_commit_group tokens %60
    %62 = tt.expand_dims %52 {axis = 1 : i32} : tensor<64xi32, #ttg.slice<{dim = 1, parent = #blocked}>> -> tensor<64x1xi32, #blocked>
    %63 = arith.muli %62, %cst_14 : tensor<64x1xi32, #blocked>
    %64 = tt.addptr %28, %63 : tensor<64x1x!tt.ptr<f16>, #blocked>, tensor<64x1xi32, #blocked>
    %65 = tt.broadcast %64 : tensor<64x1x!tt.ptr<f16>, #blocked> -> tensor<64x32x!tt.ptr<f16>, #blocked>
    %66 = tt.addptr %65, %29 : tensor<64x32x!tt.ptr<f16>, #blocked>, tensor<64x32xi32, #blocked>
    %67 = arith.cmpi slt, %62, %cst_15 : tensor<64x1xi32, #blocked>
    %68 = tt.broadcast %67 : tensor<64x1xi1, #blocked> -> tensor<64x32xi1, #blocked>
    %69 = ttg.memdesc_index %31[%c1_i32] : !ttg.memdesc<2x64x32xf16, #shared1, #smem, mutable> -> !ttg.memdesc<64x32xf16, #shared1, #smem, mutable>
    %70 = ttg.async_copy_global_to_local %66, %69 mask %68 other %cst_6 {contiguity = 8 : i32} : tensor<64x32x!tt.ptr<f16>, #blocked> -> <64x32xf16, #shared1, #smem, mutable>
    %71 = ttg.async_commit_group tokens %70
    %72:9 = scf.for %arg4 = %c0_i32 to %c128_i32 step %c64_i32 iter_args(%arg5 = %cst_5, %arg6 = %cst_4, %arg7 = %cst_3, %arg8 = %c1_i32, %arg9 = %c-1_i32, %arg10 = %40, %arg11 = %61, %arg12 = %50, %arg13 = %71) -> (tensor<16xf32, #ttg.slice<{dim = 1, parent = #mma}>>, tensor<16xf32, #ttg.slice<{dim = 1, parent = #mma}>>, tensor<16x32xf32, #mma>, i32, i32, !ttg.async.token, !ttg.async.token, !ttg.async.token, !ttg.async.token)  : i32 {
      %82 = arith.cmpi slt, %arg4, %c0_i32 : i32
      %83 = arith.addi %arg9, %c1_i32 : i32
      %84 = arith.cmpi sge, %83, %c2_i32 : i32
      %85 = arith.select %84, %c0_i32, %83 : i32
      %86 = tt.splat %arg4 : i32 -> tensor<64xi32, #ttg.slice<{dim = 0, parent = #mma}>>
      %87 = arith.addi %86, %6 : tensor<64xi32, #ttg.slice<{dim = 0, parent = #mma}>>
      %88 = tt.expand_dims %87 {axis = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 0, parent = #mma}>> -> tensor<1x64xi32, #mma>
      %89 = arith.cmpi slt, %88, %cst_16 : tensor<1x64xi32, #mma>
      %90 = ttg.async_wait %arg10, %arg12 {num = 2 : i32}
      %91 = ttg.memdesc_index %30[%85] : !ttg.memdesc<2x32x64xf16, #shared, #smem, mutable> -> !ttg.memdesc<32x64xf16, #shared, #smem, mutable>
      %92 = ttg.local_load %91 token %90 : !ttg.memdesc<32x64xf16, #shared, #smem, mutable> -> tensor<32x64xf16, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 2}>>
      %93 = tt.dot %27, %92, %cst_13, inputPrecision = tf32 : tensor<16x32xf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 2}>> * tensor<32x64xf16, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 2}>> -> tensor<16x64xf32, #mma>
      %94 = arith.mulf %93, %cst_2 : tensor<16x64xf32, #mma>
      %95 = tt.broadcast %89 : tensor<1x64xi1, #mma> -> tensor<16x64xi1, #mma>
      %96 = arith.select %95, %94, %cst_1 : tensor<16x64xi1, #mma>, tensor<16x64xf32, #mma>
      %97 = "tt.reduce"(%96) <{axis = 1 : i32}> ({
      ^bb0(%arg14: f32, %arg15: f32):
        %147 = arith.maxnumf %arg14, %arg15 : f32
        tt.reduce.return %147 : f32
      }) : (tensor<16x64xf32, #mma>) -> tensor<16xf32, #ttg.slice<{dim = 1, parent = #mma}>>
      %98 = arith.maxnumf %arg5, %97 : tensor<16xf32, #ttg.slice<{dim = 1, parent = #mma}>>
      %99 = arith.subf %arg5, %98 : tensor<16xf32, #ttg.slice<{dim = 1, parent = #mma}>>
      %100 = math.exp2 %99 : tensor<16xf32, #ttg.slice<{dim = 1, parent = #mma}>>
      %101 = tt.expand_dims %98 {axis = 1 : i32} : tensor<16xf32, #ttg.slice<{dim = 1, parent = #mma}>> -> tensor<16x1xf32, #mma>
      %102 = tt.broadcast %101 : tensor<16x1xf32, #mma> -> tensor<16x64xf32, #mma>
      %103 = arith.subf %96, %102 : tensor<16x64xf32, #mma>
      %104 = math.exp2 %103 : tensor<16x64xf32, #mma>
      %105 = ttg.memdesc_index %31[%85] : !ttg.memdesc<2x64x32xf16, #shared1, #smem, mutable> -> !ttg.memdesc<64x32xf16, #shared1, #smem, mutable>
      %106 = ttg.local_load %105 token %90 : !ttg.memdesc<64x32xf16, #shared1, #smem, mutable> -> tensor<64x32xf16, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 2}>>
      %107 = tt.expand_dims %100 {axis = 1 : i32} : tensor<16xf32, #ttg.slice<{dim = 1, parent = #mma}>> -> tensor<16x1xf32, #mma>
      %108 = tt.broadcast %107 : tensor<16x1xf32, #mma> -> tensor<16x32xf32, #mma>
      %109 = arith.mulf %arg7, %108 : tensor<16x32xf32, #mma>
      %110 = arith.truncf %104 : tensor<16x64xf32, #mma> to tensor<16x64xf16, #mma>
      %111 = ttg.convert_layout %110 : tensor<16x64xf16, #mma> -> tensor<16x64xf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 2}>>
      %112 = tt.dot %111, %106, %109, inputPrecision = tf32 : tensor<16x64xf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 2}>> * tensor<64x32xf16, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 2}>> -> tensor<16x32xf32, #mma>
      %113 = arith.mulf %arg6, %100 : tensor<16xf32, #ttg.slice<{dim = 1, parent = #mma}>>
      %114 = "tt.reduce"(%104) <{axis = 1 : i32}> ({
      ^bb0(%arg14: f32, %arg15: f32):
        %147 = arith.addf %arg14, %arg15 : f32
        tt.reduce.return %147 : f32
      }) : (tensor<16x64xf32, #mma>) -> tensor<16xf32, #ttg.slice<{dim = 1, parent = #mma}>>
      %115 = arith.addf %113, %114 : tensor<16xf32, #ttg.slice<{dim = 1, parent = #mma}>>
      %116 = arith.addi %arg8, %c1_i32 : i32
      %117 = arith.cmpi sge, %116, %c2_i32 : i32
      %118 = arith.select %117, %c0_i32, %116 : i32
      %119 = arith.addi %arg4, %c128_i32 : i32
      %120 = tt.splat %119 : i32 -> tensor<64xi32, #ttg.slice<{dim = 0, parent = #blocked1}>>
      %121 = tt.splat %119 : i32 -> tensor<64xi32, #ttg.slice<{dim = 1, parent = #blocked}>>
      %122 = arith.addi %120, %5 : tensor<64xi32, #ttg.slice<{dim = 0, parent = #blocked1}>>
      %123 = arith.addi %121, %7 : tensor<64xi32, #ttg.slice<{dim = 1, parent = #blocked}>>
      %124 = tt.expand_dims %122 {axis = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 0, parent = #blocked1}>> -> tensor<1x64xi32, #blocked1>
      %125 = arith.muli %124, %cst_11 : tensor<1x64xi32, #blocked1>
      %126 = tt.broadcast %125 : tensor<1x64xi32, #blocked1> -> tensor<32x64xi32, #blocked1>
      %127 = tt.addptr %26, %126 : tensor<32x64x!tt.ptr<f16>, #blocked1>, tensor<32x64xi32, #blocked1>
      %128 = arith.cmpi slt, %124, %cst_12 : tensor<1x64xi32, #blocked1>
      %129 = tt.broadcast %128 : tensor<1x64xi1, #blocked1> -> tensor<32x64xi1, #blocked1>
      %130 = ttg.memdesc_index %30[%118] : !ttg.memdesc<2x32x64xf16, #shared, #smem, mutable> -> !ttg.memdesc<32x64xf16, #shared, #smem, mutable>
      %131 = tt.splat %82 : i1 -> tensor<32x64xi1, #blocked1>
      %132 = arith.andi %131, %129 : tensor<32x64xi1, #blocked1>
      %133 = ttg.async_copy_global_to_local %127, %130 mask %132 other %cst_7 {contiguity = 8 : i32} : tensor<32x64x!tt.ptr<f16>, #blocked1> -> <32x64xf16, #shared, #smem, mutable>
      %134 = ttg.async_commit_group tokens %133
      %135 = tt.expand_dims %123 {axis = 1 : i32} : tensor<64xi32, #ttg.slice<{dim = 1, parent = #blocked}>> -> tensor<64x1xi32, #blocked>
      %136 = arith.muli %135, %cst_14 : tensor<64x1xi32, #blocked>
      %137 = tt.addptr %28, %136 : tensor<64x1x!tt.ptr<f16>, #blocked>, tensor<64x1xi32, #blocked>
      %138 = tt.broadcast %137 : tensor<64x1x!tt.ptr<f16>, #blocked> -> tensor<64x32x!tt.ptr<f16>, #blocked>
      %139 = tt.addptr %138, %29 : tensor<64x32x!tt.ptr<f16>, #blocked>, tensor<64x32xi32, #blocked>
      %140 = arith.cmpi slt, %135, %cst_15 : tensor<64x1xi32, #blocked>
      %141 = tt.broadcast %140 : tensor<64x1xi1, #blocked> -> tensor<64x32xi1, #blocked>
      %142 = ttg.memdesc_index %31[%118] : !ttg.memdesc<2x64x32xf16, #shared1, #smem, mutable> -> !ttg.memdesc<64x32xf16, #shared1, #smem, mutable>
      %143 = tt.splat %82 : i1 -> tensor<64x32xi1, #blocked>
      %144 = arith.andi %143, %141 : tensor<64x32xi1, #blocked>
      %145 = ttg.async_copy_global_to_local %139, %142 mask %144 other %cst_6 {contiguity = 8 : i32} : tensor<64x32x!tt.ptr<f16>, #blocked> -> <64x32xf16, #shared1, #smem, mutable>
      %146 = ttg.async_commit_group tokens %145
      scf.yield %98, %115, %112, %118, %85, %arg11, %134, %arg13, %146 : tensor<16xf32, #ttg.slice<{dim = 1, parent = #mma}>>, tensor<16xf32, #ttg.slice<{dim = 1, parent = #mma}>>, tensor<16x32xf32, #mma>, i32, i32, !ttg.async.token, !ttg.async.token, !ttg.async.token, !ttg.async.token
    }
    %73 = ttg.async_wait {num = 0 : i32}
    ttg.local_dealloc %31 : !ttg.memdesc<2x64x32xf16, #shared1, #smem, mutable>
    ttg.local_dealloc %30 : !ttg.memdesc<2x32x64xf16, #shared, #smem, mutable>
    %74 = tt.expand_dims %72#1 {axis = 1 : i32} : tensor<16xf32, #ttg.slice<{dim = 1, parent = #mma}>> -> tensor<16x1xf32, #mma>
    %75 = tt.broadcast %74 : tensor<16x1xf32, #mma> -> tensor<16x32xf32, #mma>
    %76 = arith.divf %72#2, %75 : tensor<16x32xf32, #mma>
    %77 = tt.splat %arg3 : !tt.ptr<f32> -> tensor<16x1x!tt.ptr<f32>, #blocked2>
    %78 = tt.addptr %77, %9 : tensor<16x1x!tt.ptr<f32>, #blocked2>, tensor<16x1xi32, #blocked2>
    %79 = tt.broadcast %78 : tensor<16x1x!tt.ptr<f32>, #blocked2> -> tensor<16x32x!tt.ptr<f32>, #blocked2>
    %80 = tt.addptr %79, %17 : tensor<16x32x!tt.ptr<f32>, #blocked2>, tensor<16x32xi32, #blocked2>
    %81 = ttg.convert_layout %76 : tensor<16x32xf32, #mma> -> tensor<16x32xf32, #blocked2>
    tt.store %80, %81, %20 : tensor<16x32x!tt.ptr<f32>, #blocked2>
    tt.return
  }
}

