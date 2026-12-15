#blocked = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [8, 4], warpsPerCTA = [4, 1], order = [1, 0]}>
#blocked1 = #ttg.blocked<{sizePerThread = [8, 1], threadsPerWarp = [4, 8], warpsPerCTA = [1, 4], order = [0, 1]}>
#blocked2 = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [4, 8], warpsPerCTA = [4, 1], order = [1, 0]}>
#mma = #ttg.nvidia_mma<{versionMajor = 2, versionMinor = 0, warpsPerCTA = [4, 1], instrShape = [16, 8]}>
#shared = #ttg.swizzled_shared<{vec = 8, perPhase = 2, maxPhase = 4, order = [0, 1]}>
#shared1 = #ttg.swizzled_shared<{vec = 8, perPhase = 2, maxPhase = 4, order = [1, 0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:89", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @attention(%arg0: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %arg1: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %arg2: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %arg3: !tt.ptr<f32> {tt.divisibility = 16 : i32}) attributes {noinline = false} {
    %c64_i32 = arith.constant 64 : i32
    %cst = arith.constant dense<32> : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked}>>
    %cst_0 = arith.constant dense<32> : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked1}>>
    %c2_i32 = arith.constant 2 : i32
    %c1_i32 = arith.constant 1 : i32
    %c-1_i32 = arith.constant -1 : i32
    %cst_1 = arith.constant dense<0xFF800000> : tensor<32x32xf32, #mma>
    %cst_2 = arith.constant dense<0.255034864> : tensor<32x32xf32, #mma>
    %cst_3 = arith.constant dense<0.000000e+00> : tensor<32x32xf32, #mma>
    %cst_4 = arith.constant dense<0.000000e+00> : tensor<32xf32, #ttg.slice<{dim = 1, parent = #mma}>>
    %cst_5 = arith.constant dense<0xFF800000> : tensor<32xf32, #ttg.slice<{dim = 1, parent = #mma}>>
    %c0_i32 = arith.constant 0 : i32
    %c128_i32 = arith.constant 128 : i32
    %cst_6 = arith.constant dense<0.000000e+00> : tensor<32x32xf16, #blocked1>
    %cst_7 = arith.constant dense<0.000000e+00> : tensor<32x32xf16, #blocked>
    %c32_i32 = arith.constant 32 : i32
    %cst_8 = arith.constant dense<32> : tensor<32x1xi32, #blocked>
    %cst_9 = arith.constant dense<32> : tensor<32x1xi32, #blocked2>
    %cst_10 = arith.constant dense<128> : tensor<32x1xi32, #blocked>
    %cst_11 = arith.constant dense<128> : tensor<32x1xi32, #blocked2>
    %cst_12 = arith.constant dense<32> : tensor<1x32xi32, #blocked1>
    %cst_13 = arith.constant dense<128> : tensor<1x32xi32, #blocked1>
    %cst_14 = arith.constant dense<128> : tensor<1x32xi32, #mma>
    %0 = tt.get_program_id x : i32
    %1 = arith.muli %0, %c32_i32 : i32
    %2 = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked}>>
    %3 = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked2}>>
    %4 = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #mma}>>
    %5 = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked1}>>
    %6 = tt.splat %1 : i32 -> tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked}>>
    %7 = tt.splat %1 : i32 -> tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked2}>>
    %8 = arith.addi %6, %2 : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked}>>
    %9 = arith.addi %7, %3 : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked2}>>
    %10 = tt.expand_dims %8 {axis = 1 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked}>> -> tensor<32x1xi32, #blocked>
    %11 = tt.expand_dims %9 {axis = 1 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked2}>> -> tensor<32x1xi32, #blocked2>
    %12 = arith.muli %10, %cst_8 : tensor<32x1xi32, #blocked>
    %13 = arith.muli %11, %cst_9 : tensor<32x1xi32, #blocked2>
    %14 = tt.splat %arg0 : !tt.ptr<f16> -> tensor<32x1x!tt.ptr<f16>, #blocked>
    %15 = tt.addptr %14, %12 : tensor<32x1x!tt.ptr<f16>, #blocked>, tensor<32x1xi32, #blocked>
    %16 = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked}>>
    %17 = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked2}>>
    %18 = tt.expand_dims %16 {axis = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked}>> -> tensor<1x32xi32, #blocked>
    %19 = tt.expand_dims %17 {axis = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked2}>> -> tensor<1x32xi32, #blocked2>
    %20 = tt.broadcast %15 : tensor<32x1x!tt.ptr<f16>, #blocked> -> tensor<32x32x!tt.ptr<f16>, #blocked>
    %21 = tt.broadcast %18 : tensor<1x32xi32, #blocked> -> tensor<32x32xi32, #blocked>
    %22 = tt.broadcast %19 : tensor<1x32xi32, #blocked2> -> tensor<32x32xi32, #blocked2>
    %23 = tt.addptr %20, %21 : tensor<32x32x!tt.ptr<f16>, #blocked>, tensor<32x32xi32, #blocked>
    %24 = arith.cmpi slt, %10, %cst_10 : tensor<32x1xi32, #blocked>
    %25 = arith.cmpi slt, %11, %cst_11 : tensor<32x1xi32, #blocked2>
    %26 = tt.broadcast %24 : tensor<32x1xi1, #blocked> -> tensor<32x32xi1, #blocked>
    %27 = tt.broadcast %25 : tensor<32x1xi1, #blocked2> -> tensor<32x32xi1, #blocked2>
    %28 = tt.load %23, %26, %cst_7 : tensor<32x32x!tt.ptr<f16>, #blocked>
    %29 = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked1}>>
    %30 = tt.expand_dims %29 {axis = 1 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked1}>> -> tensor<32x1xi32, #blocked1>
    %31 = tt.splat %arg1 : !tt.ptr<f16> -> tensor<32x1x!tt.ptr<f16>, #blocked1>
    %32 = tt.addptr %31, %30 : tensor<32x1x!tt.ptr<f16>, #blocked1>, tensor<32x1xi32, #blocked1>
    %33 = tt.broadcast %32 : tensor<32x1x!tt.ptr<f16>, #blocked1> -> tensor<32x32x!tt.ptr<f16>, #blocked1>
    %34 = ttg.convert_layout %28 : tensor<32x32xf16, #blocked> -> tensor<32x32xf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 2}>>
    %35 = tt.splat %arg2 : !tt.ptr<f16> -> tensor<32x1x!tt.ptr<f16>, #blocked>
    %36 = ttg.local_alloc : () -> !ttg.memdesc<2x32x32xf16, #shared, #smem, mutable>
    %37 = ttg.local_alloc : () -> !ttg.memdesc<2x32x32xf16, #shared1, #smem, mutable>
    %38 = tt.expand_dims %5 {axis = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked1}>> -> tensor<1x32xi32, #blocked1>
    %39 = arith.muli %38, %cst_12 : tensor<1x32xi32, #blocked1>
    %40 = tt.broadcast %39 : tensor<1x32xi32, #blocked1> -> tensor<32x32xi32, #blocked1>
    %41 = tt.addptr %33, %40 : tensor<32x32x!tt.ptr<f16>, #blocked1>, tensor<32x32xi32, #blocked1>
    %42 = arith.cmpi slt, %38, %cst_13 : tensor<1x32xi32, #blocked1>
    %43 = tt.broadcast %42 : tensor<1x32xi1, #blocked1> -> tensor<32x32xi1, #blocked1>
    %44 = ttg.memdesc_index %36[%c0_i32] : !ttg.memdesc<2x32x32xf16, #shared, #smem, mutable> -> !ttg.memdesc<32x32xf16, #shared, #smem, mutable>
    %45 = ttg.async_copy_global_to_local %41, %44 mask %43 other %cst_6 {contiguity = 8 : i32} : tensor<32x32x!tt.ptr<f16>, #blocked1> -> <32x32xf16, #shared, #smem, mutable>
    %46 = ttg.async_commit_group tokens %45
    %47 = tt.expand_dims %2 {axis = 1 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked}>> -> tensor<32x1xi32, #blocked>
    %48 = arith.muli %47, %cst_8 : tensor<32x1xi32, #blocked>
    %49 = tt.addptr %35, %48 : tensor<32x1x!tt.ptr<f16>, #blocked>, tensor<32x1xi32, #blocked>
    %50 = tt.broadcast %49 : tensor<32x1x!tt.ptr<f16>, #blocked> -> tensor<32x32x!tt.ptr<f16>, #blocked>
    %51 = tt.addptr %50, %21 : tensor<32x32x!tt.ptr<f16>, #blocked>, tensor<32x32xi32, #blocked>
    %52 = arith.cmpi slt, %47, %cst_10 : tensor<32x1xi32, #blocked>
    %53 = tt.broadcast %52 : tensor<32x1xi1, #blocked> -> tensor<32x32xi1, #blocked>
    %54 = ttg.memdesc_index %37[%c0_i32] : !ttg.memdesc<2x32x32xf16, #shared1, #smem, mutable> -> !ttg.memdesc<32x32xf16, #shared1, #smem, mutable>
    %55 = ttg.async_copy_global_to_local %51, %54 mask %53 other %cst_7 {contiguity = 8 : i32} : tensor<32x32x!tt.ptr<f16>, #blocked> -> <32x32xf16, #shared1, #smem, mutable>
    %56 = ttg.async_commit_group tokens %55
    %57 = arith.addi %5, %cst_0 : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked1}>>
    %58 = arith.addi %2, %cst : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked}>>
    %59 = tt.expand_dims %57 {axis = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked1}>> -> tensor<1x32xi32, #blocked1>
    %60 = arith.muli %59, %cst_12 : tensor<1x32xi32, #blocked1>
    %61 = tt.broadcast %60 : tensor<1x32xi32, #blocked1> -> tensor<32x32xi32, #blocked1>
    %62 = tt.addptr %33, %61 : tensor<32x32x!tt.ptr<f16>, #blocked1>, tensor<32x32xi32, #blocked1>
    %63 = arith.cmpi slt, %59, %cst_13 : tensor<1x32xi32, #blocked1>
    %64 = tt.broadcast %63 : tensor<1x32xi1, #blocked1> -> tensor<32x32xi1, #blocked1>
    %65 = ttg.memdesc_index %36[%c1_i32] : !ttg.memdesc<2x32x32xf16, #shared, #smem, mutable> -> !ttg.memdesc<32x32xf16, #shared, #smem, mutable>
    %66 = ttg.async_copy_global_to_local %62, %65 mask %64 other %cst_6 {contiguity = 8 : i32} : tensor<32x32x!tt.ptr<f16>, #blocked1> -> <32x32xf16, #shared, #smem, mutable>
    %67 = ttg.async_commit_group tokens %66
    %68 = tt.expand_dims %58 {axis = 1 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked}>> -> tensor<32x1xi32, #blocked>
    %69 = arith.muli %68, %cst_8 : tensor<32x1xi32, #blocked>
    %70 = tt.addptr %35, %69 : tensor<32x1x!tt.ptr<f16>, #blocked>, tensor<32x1xi32, #blocked>
    %71 = tt.broadcast %70 : tensor<32x1x!tt.ptr<f16>, #blocked> -> tensor<32x32x!tt.ptr<f16>, #blocked>
    %72 = tt.addptr %71, %21 : tensor<32x32x!tt.ptr<f16>, #blocked>, tensor<32x32xi32, #blocked>
    %73 = arith.cmpi slt, %68, %cst_10 : tensor<32x1xi32, #blocked>
    %74 = tt.broadcast %73 : tensor<32x1xi1, #blocked> -> tensor<32x32xi1, #blocked>
    %75 = ttg.memdesc_index %37[%c1_i32] : !ttg.memdesc<2x32x32xf16, #shared1, #smem, mutable> -> !ttg.memdesc<32x32xf16, #shared1, #smem, mutable>
    %76 = ttg.async_copy_global_to_local %72, %75 mask %74 other %cst_7 {contiguity = 8 : i32} : tensor<32x32x!tt.ptr<f16>, #blocked> -> <32x32xf16, #shared1, #smem, mutable>
    %77 = ttg.async_commit_group tokens %76
    %78:9 = scf.for %arg4 = %c0_i32 to %c128_i32 step %c32_i32 iter_args(%arg5 = %cst_5, %arg6 = %cst_4, %arg7 = %cst_3, %arg8 = %c1_i32, %arg9 = %c-1_i32, %arg10 = %46, %arg11 = %67, %arg12 = %56, %arg13 = %77) -> (tensor<32xf32, #ttg.slice<{dim = 1, parent = #mma}>>, tensor<32xf32, #ttg.slice<{dim = 1, parent = #mma}>>, tensor<32x32xf32, #mma>, i32, i32, !ttg.async.token, !ttg.async.token, !ttg.async.token, !ttg.async.token)  : i32 {
      %88 = arith.cmpi slt, %arg4, %c64_i32 : i32
      %89 = arith.addi %arg9, %c1_i32 : i32
      %90 = arith.cmpi sge, %89, %c2_i32 : i32
      %91 = arith.select %90, %c0_i32, %89 : i32
      %92 = tt.splat %arg4 : i32 -> tensor<32xi32, #ttg.slice<{dim = 0, parent = #mma}>>
      %93 = arith.addi %92, %4 : tensor<32xi32, #ttg.slice<{dim = 0, parent = #mma}>>
      %94 = tt.expand_dims %93 {axis = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #mma}>> -> tensor<1x32xi32, #mma>
      %95 = arith.cmpi slt, %94, %cst_14 : tensor<1x32xi32, #mma>
      %96 = tt.broadcast %95 : tensor<1x32xi1, #mma> -> tensor<32x32xi1, #mma>
      %97 = ttg.async_wait %arg10, %arg12 {num = 2 : i32}
      %98 = ttg.memdesc_index %36[%91] : !ttg.memdesc<2x32x32xf16, #shared, #smem, mutable> -> !ttg.memdesc<32x32xf16, #shared, #smem, mutable>
      %99 = ttg.local_load %98 token %97 : !ttg.memdesc<32x32xf16, #shared, #smem, mutable> -> tensor<32x32xf16, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 2}>>
      %100 = tt.dot %34, %99, %cst_3, inputPrecision = tf32 : tensor<32x32xf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 2}>> * tensor<32x32xf16, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 2}>> -> tensor<32x32xf32, #mma>
      %101 = arith.mulf %100, %cst_2 : tensor<32x32xf32, #mma>
      %102 = arith.select %96, %101, %cst_1 : tensor<32x32xi1, #mma>, tensor<32x32xf32, #mma>
      %103 = "tt.reduce"(%102) <{axis = 1 : i32}> ({
      ^bb0(%arg14: f32, %arg15: f32):
        %153 = arith.maxnumf %arg14, %arg15 : f32
        tt.reduce.return %153 : f32
      }) : (tensor<32x32xf32, #mma>) -> tensor<32xf32, #ttg.slice<{dim = 1, parent = #mma}>>
      %104 = arith.maxnumf %arg5, %103 : tensor<32xf32, #ttg.slice<{dim = 1, parent = #mma}>>
      %105 = arith.subf %arg5, %104 : tensor<32xf32, #ttg.slice<{dim = 1, parent = #mma}>>
      %106 = math.exp2 %105 : tensor<32xf32, #ttg.slice<{dim = 1, parent = #mma}>>
      %107 = tt.expand_dims %104 {axis = 1 : i32} : tensor<32xf32, #ttg.slice<{dim = 1, parent = #mma}>> -> tensor<32x1xf32, #mma>
      %108 = tt.broadcast %107 : tensor<32x1xf32, #mma> -> tensor<32x32xf32, #mma>
      %109 = arith.subf %102, %108 : tensor<32x32xf32, #mma>
      %110 = math.exp2 %109 : tensor<32x32xf32, #mma>
      %111 = ttg.memdesc_index %37[%91] : !ttg.memdesc<2x32x32xf16, #shared1, #smem, mutable> -> !ttg.memdesc<32x32xf16, #shared1, #smem, mutable>
      %112 = ttg.local_load %111 token %97 : !ttg.memdesc<32x32xf16, #shared1, #smem, mutable> -> tensor<32x32xf16, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 2}>>
      %113 = tt.expand_dims %106 {axis = 1 : i32} : tensor<32xf32, #ttg.slice<{dim = 1, parent = #mma}>> -> tensor<32x1xf32, #mma>
      %114 = tt.broadcast %113 : tensor<32x1xf32, #mma> -> tensor<32x32xf32, #mma>
      %115 = arith.mulf %arg7, %114 : tensor<32x32xf32, #mma>
      %116 = arith.truncf %110 : tensor<32x32xf32, #mma> to tensor<32x32xf16, #mma>
      %117 = ttg.convert_layout %116 : tensor<32x32xf16, #mma> -> tensor<32x32xf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 2}>>
      %118 = tt.dot %117, %112, %115, inputPrecision = tf32 : tensor<32x32xf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 2}>> * tensor<32x32xf16, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 2}>> -> tensor<32x32xf32, #mma>
      %119 = arith.mulf %arg6, %106 : tensor<32xf32, #ttg.slice<{dim = 1, parent = #mma}>>
      %120 = "tt.reduce"(%110) <{axis = 1 : i32}> ({
      ^bb0(%arg14: f32, %arg15: f32):
        %153 = arith.addf %arg14, %arg15 : f32
        tt.reduce.return %153 : f32
      }) : (tensor<32x32xf32, #mma>) -> tensor<32xf32, #ttg.slice<{dim = 1, parent = #mma}>>
      %121 = arith.addf %119, %120 : tensor<32xf32, #ttg.slice<{dim = 1, parent = #mma}>>
      %122 = arith.addi %arg8, %c1_i32 : i32
      %123 = arith.cmpi sge, %122, %c2_i32 : i32
      %124 = arith.select %123, %c0_i32, %122 : i32
      %125 = arith.addi %arg4, %c64_i32 : i32
      %126 = tt.splat %125 : i32 -> tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked1}>>
      %127 = tt.splat %125 : i32 -> tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked}>>
      %128 = arith.addi %126, %5 : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked1}>>
      %129 = arith.addi %127, %2 : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked}>>
      %130 = tt.expand_dims %128 {axis = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked1}>> -> tensor<1x32xi32, #blocked1>
      %131 = arith.muli %130, %cst_12 : tensor<1x32xi32, #blocked1>
      %132 = tt.broadcast %131 : tensor<1x32xi32, #blocked1> -> tensor<32x32xi32, #blocked1>
      %133 = tt.addptr %33, %132 : tensor<32x32x!tt.ptr<f16>, #blocked1>, tensor<32x32xi32, #blocked1>
      %134 = arith.cmpi slt, %130, %cst_13 : tensor<1x32xi32, #blocked1>
      %135 = tt.broadcast %134 : tensor<1x32xi1, #blocked1> -> tensor<32x32xi1, #blocked1>
      %136 = ttg.memdesc_index %36[%124] : !ttg.memdesc<2x32x32xf16, #shared, #smem, mutable> -> !ttg.memdesc<32x32xf16, #shared, #smem, mutable>
      %137 = tt.splat %88 : i1 -> tensor<32x32xi1, #blocked1>
      %138 = arith.andi %137, %135 : tensor<32x32xi1, #blocked1>
      %139 = ttg.async_copy_global_to_local %133, %136 mask %138 other %cst_6 {contiguity = 8 : i32} : tensor<32x32x!tt.ptr<f16>, #blocked1> -> <32x32xf16, #shared, #smem, mutable>
      %140 = ttg.async_commit_group tokens %139
      %141 = tt.expand_dims %129 {axis = 1 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked}>> -> tensor<32x1xi32, #blocked>
      %142 = arith.muli %141, %cst_8 : tensor<32x1xi32, #blocked>
      %143 = tt.addptr %35, %142 : tensor<32x1x!tt.ptr<f16>, #blocked>, tensor<32x1xi32, #blocked>
      %144 = tt.broadcast %143 : tensor<32x1x!tt.ptr<f16>, #blocked> -> tensor<32x32x!tt.ptr<f16>, #blocked>
      %145 = tt.addptr %144, %21 : tensor<32x32x!tt.ptr<f16>, #blocked>, tensor<32x32xi32, #blocked>
      %146 = arith.cmpi slt, %141, %cst_10 : tensor<32x1xi32, #blocked>
      %147 = tt.broadcast %146 : tensor<32x1xi1, #blocked> -> tensor<32x32xi1, #blocked>
      %148 = ttg.memdesc_index %37[%124] : !ttg.memdesc<2x32x32xf16, #shared1, #smem, mutable> -> !ttg.memdesc<32x32xf16, #shared1, #smem, mutable>
      %149 = tt.splat %88 : i1 -> tensor<32x32xi1, #blocked>
      %150 = arith.andi %149, %147 : tensor<32x32xi1, #blocked>
      %151 = ttg.async_copy_global_to_local %145, %148 mask %150 other %cst_7 {contiguity = 8 : i32} : tensor<32x32x!tt.ptr<f16>, #blocked> -> <32x32xf16, #shared1, #smem, mutable>
      %152 = ttg.async_commit_group tokens %151
      scf.yield %104, %121, %118, %124, %91, %arg11, %140, %arg13, %152 : tensor<32xf32, #ttg.slice<{dim = 1, parent = #mma}>>, tensor<32xf32, #ttg.slice<{dim = 1, parent = #mma}>>, tensor<32x32xf32, #mma>, i32, i32, !ttg.async.token, !ttg.async.token, !ttg.async.token, !ttg.async.token
    }
    %79 = ttg.async_wait {num = 0 : i32}
    ttg.local_dealloc %37 : !ttg.memdesc<2x32x32xf16, #shared1, #smem, mutable>
    ttg.local_dealloc %36 : !ttg.memdesc<2x32x32xf16, #shared, #smem, mutable>
    %80 = tt.expand_dims %78#1 {axis = 1 : i32} : tensor<32xf32, #ttg.slice<{dim = 1, parent = #mma}>> -> tensor<32x1xf32, #mma>
    %81 = tt.broadcast %80 : tensor<32x1xf32, #mma> -> tensor<32x32xf32, #mma>
    %82 = arith.divf %78#2, %81 : tensor<32x32xf32, #mma>
    %83 = tt.splat %arg3 : !tt.ptr<f32> -> tensor<32x1x!tt.ptr<f32>, #blocked2>
    %84 = tt.addptr %83, %13 : tensor<32x1x!tt.ptr<f32>, #blocked2>, tensor<32x1xi32, #blocked2>
    %85 = tt.broadcast %84 : tensor<32x1x!tt.ptr<f32>, #blocked2> -> tensor<32x32x!tt.ptr<f32>, #blocked2>
    %86 = tt.addptr %85, %22 : tensor<32x32x!tt.ptr<f32>, #blocked2>, tensor<32x32xi32, #blocked2>
    %87 = ttg.convert_layout %82 : tensor<32x32xf32, #mma> -> tensor<32x32xf32, #blocked2>
    tt.store %86, %87, %27 : tensor<32x32x!tt.ptr<f32>, #blocked2>
    tt.return
  }
}

