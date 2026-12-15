#blocked = #ttg.blocked<{sizePerThread = [8, 1], threadsPerWarp = [8, 4], warpsPerCTA = [1, 4], order = [0, 1]}>
#blocked1 = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [2, 16], warpsPerCTA = [4, 1], order = [1, 0]}>
#blocked2 = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [4, 8], warpsPerCTA = [4, 1], order = [1, 0]}>
#mma = #ttg.nvidia_mma<{versionMajor = 2, versionMinor = 0, warpsPerCTA = [1, 4], instrShape = [16, 8]}>
#shared = #ttg.swizzled_shared<{vec = 8, perPhase = 1, maxPhase = 8, order = [1, 0]}>
#shared1 = #ttg.swizzled_shared<{vec = 8, perPhase = 1, maxPhase = 8, order = [0, 1]}>
#shared2 = #ttg.swizzled_shared<{vec = 8, perPhase = 2, maxPhase = 4, order = [1, 0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:89", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @attention(%arg0: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %arg1: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %arg2: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %arg3: !tt.ptr<f32> {tt.divisibility = 16 : i32}) attributes {noinline = false} {
    %cst = arith.constant dense<1024> : tensor<1x32xi32, #mma>
    %cst_0 = arith.constant dense<0.000000e+00> : tensor<32x32xf32, #mma>
    %cst_1 = arith.constant dense<1024> : tensor<1x32xi32, #blocked>
    %cst_2 = arith.constant dense<64> : tensor<1x32xi32, #blocked>
    %cst_3 = arith.constant dense<1024> : tensor<32x1xi32, #blocked1>
    %cst_4 = arith.constant dense<1024> : tensor<32x1xi32, #blocked2>
    %cst_5 = arith.constant dense<64> : tensor<32x1xi32, #blocked1>
    %cst_6 = arith.constant dense<64> : tensor<32x1xi32, #blocked2>
    %c32_i32 = arith.constant 32 : i32
    %cst_7 = arith.constant dense<0.000000e+00> : tensor<32x64xf16, #blocked2>
    %cst_8 = arith.constant dense<0.000000e+00> : tensor<64x32xf16, #blocked>
    %c1024_i32 = arith.constant 1024 : i32
    %c0_i32 = arith.constant 0 : i32
    %cst_9 = arith.constant dense<0xFF800000> : tensor<32xf32, #ttg.slice<{dim = 1, parent = #mma}>>
    %cst_10 = arith.constant dense<0.000000e+00> : tensor<32xf32, #ttg.slice<{dim = 1, parent = #mma}>>
    %cst_11 = arith.constant dense<0.000000e+00> : tensor<32x64xf32, #mma>
    %cst_12 = arith.constant dense<0.180336878> : tensor<32x32xf32, #mma>
    %cst_13 = arith.constant dense<0xFF800000> : tensor<32x32xf32, #mma>
    %c-1_i32 = arith.constant -1 : i32
    %c1_i32 = arith.constant 1 : i32
    %c2_i32 = arith.constant 2 : i32
    %cst_14 = arith.constant dense<32> : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked}>>
    %cst_15 = arith.constant dense<32> : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked2}>>
    %c960_i32 = arith.constant 960 : i32
    %c64_i32 = arith.constant 64 : i32
    %0 = tt.get_program_id x : i32
    %1 = arith.muli %0, %c32_i32 : i32
    %2 = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked2}>>
    %3 = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked1}>>
    %4 = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked}>>
    %5 = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #mma}>>
    %6 = tt.splat %1 : i32 -> tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked2}>>
    %7 = tt.splat %1 : i32 -> tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked1}>>
    %8 = arith.addi %6, %2 : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked2}>>
    %9 = arith.addi %7, %3 : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked1}>>
    %10 = tt.expand_dims %8 {axis = 1 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked2}>> -> tensor<32x1xi32, #blocked2>
    %11 = tt.expand_dims %9 {axis = 1 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked1}>> -> tensor<32x1xi32, #blocked1>
    %12 = arith.muli %10, %cst_6 : tensor<32x1xi32, #blocked2>
    %13 = arith.muli %11, %cst_5 : tensor<32x1xi32, #blocked1>
    %14 = tt.splat %arg0 : !tt.ptr<f16> -> tensor<32x1x!tt.ptr<f16>, #blocked2>
    %15 = tt.addptr %14, %12 : tensor<32x1x!tt.ptr<f16>, #blocked2>, tensor<32x1xi32, #blocked2>
    %16 = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 0, parent = #blocked2}>>
    %17 = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 0, parent = #blocked1}>>
    %18 = tt.expand_dims %16 {axis = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 0, parent = #blocked2}>> -> tensor<1x64xi32, #blocked2>
    %19 = tt.expand_dims %17 {axis = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 0, parent = #blocked1}>> -> tensor<1x64xi32, #blocked1>
    %20 = tt.broadcast %15 : tensor<32x1x!tt.ptr<f16>, #blocked2> -> tensor<32x64x!tt.ptr<f16>, #blocked2>
    %21 = tt.broadcast %18 : tensor<1x64xi32, #blocked2> -> tensor<32x64xi32, #blocked2>
    %22 = tt.broadcast %19 : tensor<1x64xi32, #blocked1> -> tensor<32x64xi32, #blocked1>
    %23 = tt.addptr %20, %21 : tensor<32x64x!tt.ptr<f16>, #blocked2>, tensor<32x64xi32, #blocked2>
    %24 = arith.cmpi slt, %10, %cst_4 : tensor<32x1xi32, #blocked2>
    %25 = arith.cmpi slt, %11, %cst_3 : tensor<32x1xi32, #blocked1>
    %26 = tt.broadcast %24 : tensor<32x1xi1, #blocked2> -> tensor<32x64xi1, #blocked2>
    %27 = tt.broadcast %25 : tensor<32x1xi1, #blocked1> -> tensor<32x64xi1, #blocked1>
    %28 = tt.load %23, %26, %cst_7 : tensor<32x64x!tt.ptr<f16>, #blocked2>
    %29 = ttg.local_alloc %28 : (tensor<32x64xf16, #blocked2>) -> !ttg.memdesc<32x64xf16, #shared, #smem>
    %30 = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 1, parent = #blocked}>>
    %31 = tt.expand_dims %30 {axis = 1 : i32} : tensor<64xi32, #ttg.slice<{dim = 1, parent = #blocked}>> -> tensor<64x1xi32, #blocked>
    %32 = tt.splat %arg1 : !tt.ptr<f16> -> tensor<64x1x!tt.ptr<f16>, #blocked>
    %33 = tt.addptr %32, %31 : tensor<64x1x!tt.ptr<f16>, #blocked>, tensor<64x1xi32, #blocked>
    %34 = tt.broadcast %33 : tensor<64x1x!tt.ptr<f16>, #blocked> -> tensor<64x32x!tt.ptr<f16>, #blocked>
    %35 = tt.splat %arg2 : !tt.ptr<f16> -> tensor<32x1x!tt.ptr<f16>, #blocked2>
    %36 = ttg.local_alloc : () -> !ttg.memdesc<2x64x32xf16, #shared1, #smem, mutable>
    %37 = ttg.local_alloc : () -> !ttg.memdesc<2x32x64xf16, #shared, #smem, mutable>
    %38 = tt.expand_dims %4 {axis = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked}>> -> tensor<1x32xi32, #blocked>
    %39 = arith.muli %38, %cst_2 : tensor<1x32xi32, #blocked>
    %40 = tt.broadcast %39 : tensor<1x32xi32, #blocked> -> tensor<64x32xi32, #blocked>
    %41 = tt.addptr %34, %40 : tensor<64x32x!tt.ptr<f16>, #blocked>, tensor<64x32xi32, #blocked>
    %42 = arith.cmpi slt, %38, %cst_1 : tensor<1x32xi32, #blocked>
    %43 = tt.broadcast %42 : tensor<1x32xi1, #blocked> -> tensor<64x32xi1, #blocked>
    %44 = ttg.memdesc_index %36[%c0_i32] : !ttg.memdesc<2x64x32xf16, #shared1, #smem, mutable> -> !ttg.memdesc<64x32xf16, #shared1, #smem, mutable>
    %45 = ttg.async_copy_global_to_local %41, %44 mask %43 other %cst_8 {contiguity = 8 : i32} : tensor<64x32x!tt.ptr<f16>, #blocked> -> <64x32xf16, #shared1, #smem, mutable>
    %46 = ttg.async_commit_group tokens %45
    %47 = tt.expand_dims %2 {axis = 1 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked2}>> -> tensor<32x1xi32, #blocked2>
    %48 = arith.muli %47, %cst_6 : tensor<32x1xi32, #blocked2>
    %49 = tt.addptr %35, %48 : tensor<32x1x!tt.ptr<f16>, #blocked2>, tensor<32x1xi32, #blocked2>
    %50 = tt.broadcast %49 : tensor<32x1x!tt.ptr<f16>, #blocked2> -> tensor<32x64x!tt.ptr<f16>, #blocked2>
    %51 = tt.addptr %50, %21 : tensor<32x64x!tt.ptr<f16>, #blocked2>, tensor<32x64xi32, #blocked2>
    %52 = arith.cmpi slt, %47, %cst_4 : tensor<32x1xi32, #blocked2>
    %53 = tt.broadcast %52 : tensor<32x1xi1, #blocked2> -> tensor<32x64xi1, #blocked2>
    %54 = ttg.memdesc_index %37[%c0_i32] : !ttg.memdesc<2x32x64xf16, #shared, #smem, mutable> -> !ttg.memdesc<32x64xf16, #shared, #smem, mutable>
    %55 = ttg.async_copy_global_to_local %51, %54 mask %53 other %cst_7 {contiguity = 8 : i32} : tensor<32x64x!tt.ptr<f16>, #blocked2> -> <32x64xf16, #shared, #smem, mutable>
    %56 = ttg.async_commit_group tokens %55
    %57 = arith.addi %4, %cst_14 : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked}>>
    %58 = arith.addi %2, %cst_15 : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked2}>>
    %59 = tt.expand_dims %57 {axis = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked}>> -> tensor<1x32xi32, #blocked>
    %60 = arith.muli %59, %cst_2 : tensor<1x32xi32, #blocked>
    %61 = tt.broadcast %60 : tensor<1x32xi32, #blocked> -> tensor<64x32xi32, #blocked>
    %62 = tt.addptr %34, %61 : tensor<64x32x!tt.ptr<f16>, #blocked>, tensor<64x32xi32, #blocked>
    %63 = arith.cmpi slt, %59, %cst_1 : tensor<1x32xi32, #blocked>
    %64 = tt.broadcast %63 : tensor<1x32xi1, #blocked> -> tensor<64x32xi1, #blocked>
    %65 = ttg.memdesc_index %36[%c1_i32] : !ttg.memdesc<2x64x32xf16, #shared1, #smem, mutable> -> !ttg.memdesc<64x32xf16, #shared1, #smem, mutable>
    %66 = ttg.async_copy_global_to_local %62, %65 mask %64 other %cst_8 {contiguity = 8 : i32} : tensor<64x32x!tt.ptr<f16>, #blocked> -> <64x32xf16, #shared1, #smem, mutable>
    %67 = ttg.async_commit_group tokens %66
    %68 = tt.expand_dims %58 {axis = 1 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked2}>> -> tensor<32x1xi32, #blocked2>
    %69 = arith.muli %68, %cst_6 : tensor<32x1xi32, #blocked2>
    %70 = tt.addptr %35, %69 : tensor<32x1x!tt.ptr<f16>, #blocked2>, tensor<32x1xi32, #blocked2>
    %71 = tt.broadcast %70 : tensor<32x1x!tt.ptr<f16>, #blocked2> -> tensor<32x64x!tt.ptr<f16>, #blocked2>
    %72 = tt.addptr %71, %21 : tensor<32x64x!tt.ptr<f16>, #blocked2>, tensor<32x64xi32, #blocked2>
    %73 = arith.cmpi slt, %68, %cst_4 : tensor<32x1xi32, #blocked2>
    %74 = tt.broadcast %73 : tensor<32x1xi1, #blocked2> -> tensor<32x64xi1, #blocked2>
    %75 = ttg.memdesc_index %37[%c1_i32] : !ttg.memdesc<2x32x64xf16, #shared, #smem, mutable> -> !ttg.memdesc<32x64xf16, #shared, #smem, mutable>
    %76 = ttg.async_copy_global_to_local %72, %75 mask %74 other %cst_7 {contiguity = 8 : i32} : tensor<32x64x!tt.ptr<f16>, #blocked2> -> <32x64xf16, #shared, #smem, mutable>
    %77 = ttg.async_commit_group tokens %76
    %78:9 = scf.for %arg4 = %c0_i32 to %c1024_i32 step %c32_i32 iter_args(%arg5 = %cst_9, %arg6 = %cst_10, %arg7 = %cst_11, %arg8 = %c1_i32, %arg9 = %c-1_i32, %arg10 = %46, %arg11 = %67, %arg12 = %56, %arg13 = %77) -> (tensor<32xf32, #ttg.slice<{dim = 1, parent = #mma}>>, tensor<32xf32, #ttg.slice<{dim = 1, parent = #mma}>>, tensor<32x64xf32, #mma>, i32, i32, !ttg.async.token, !ttg.async.token, !ttg.async.token, !ttg.async.token)  : i32 {
      %88 = arith.cmpi slt, %arg4, %c960_i32 : i32
      %89 = arith.addi %arg9, %c1_i32 : i32
      %90 = arith.cmpi sge, %89, %c2_i32 : i32
      %91 = arith.select %90, %c0_i32, %89 : i32
      %92 = tt.splat %arg4 : i32 -> tensor<32xi32, #ttg.slice<{dim = 0, parent = #mma}>>
      %93 = arith.addi %92, %5 : tensor<32xi32, #ttg.slice<{dim = 0, parent = #mma}>>
      %94 = tt.expand_dims %93 {axis = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #mma}>> -> tensor<1x32xi32, #mma>
      %95 = arith.cmpi slt, %94, %cst : tensor<1x32xi32, #mma>
      %96 = ttg.async_wait %arg10, %arg12 {num = 2 : i32}
      %97 = ttg.memdesc_index %36[%91] : !ttg.memdesc<2x64x32xf16, #shared1, #smem, mutable> -> !ttg.memdesc<64x32xf16, #shared1, #smem, mutable>
      %98 = ttg.local_load %29 : !ttg.memdesc<32x64xf16, #shared, #smem> -> tensor<32x64xf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 2}>>
      %99 = ttg.local_load %97 token %96 : !ttg.memdesc<64x32xf16, #shared1, #smem, mutable> -> tensor<64x32xf16, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 2}>>
      %100 = tt.dot %98, %99, %cst_0, inputPrecision = tf32 : tensor<32x64xf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 2}>> * tensor<64x32xf16, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 2}>> -> tensor<32x32xf32, #mma>
      %101 = arith.mulf %100, %cst_12 : tensor<32x32xf32, #mma>
      %102 = tt.broadcast %95 : tensor<1x32xi1, #mma> -> tensor<32x32xi1, #mma>
      %103 = arith.select %102, %101, %cst_13 : tensor<32x32xi1, #mma>, tensor<32x32xf32, #mma>
      %104 = "tt.reduce"(%103) <{axis = 1 : i32}> ({
      ^bb0(%arg14: f32, %arg15: f32):
        %155 = arith.maxnumf %arg14, %arg15 : f32
        tt.reduce.return %155 : f32
      }) : (tensor<32x32xf32, #mma>) -> tensor<32xf32, #ttg.slice<{dim = 1, parent = #mma}>>
      %105 = arith.maxnumf %arg5, %104 : tensor<32xf32, #ttg.slice<{dim = 1, parent = #mma}>>
      %106 = arith.subf %arg5, %105 : tensor<32xf32, #ttg.slice<{dim = 1, parent = #mma}>>
      %107 = math.exp2 %106 : tensor<32xf32, #ttg.slice<{dim = 1, parent = #mma}>>
      %108 = tt.expand_dims %105 {axis = 1 : i32} : tensor<32xf32, #ttg.slice<{dim = 1, parent = #mma}>> -> tensor<32x1xf32, #mma>
      %109 = tt.broadcast %108 : tensor<32x1xf32, #mma> -> tensor<32x32xf32, #mma>
      %110 = arith.subf %103, %109 : tensor<32x32xf32, #mma>
      %111 = math.exp2 %110 : tensor<32x32xf32, #mma>
      %112 = ttg.memdesc_index %37[%91] : !ttg.memdesc<2x32x64xf16, #shared, #smem, mutable> -> !ttg.memdesc<32x64xf16, #shared, #smem, mutable>
      %113 = tt.expand_dims %107 {axis = 1 : i32} : tensor<32xf32, #ttg.slice<{dim = 1, parent = #mma}>> -> tensor<32x1xf32, #mma>
      %114 = tt.broadcast %113 : tensor<32x1xf32, #mma> -> tensor<32x64xf32, #mma>
      %115 = arith.mulf %arg7, %114 : tensor<32x64xf32, #mma>
      %116 = arith.truncf %111 : tensor<32x32xf32, #mma> to tensor<32x32xf16, #mma>
      %117 = ttg.local_alloc %116 : (tensor<32x32xf16, #mma>) -> !ttg.memdesc<32x32xf16, #shared2, #smem>
      %118 = ttg.local_load %117 : !ttg.memdesc<32x32xf16, #shared2, #smem> -> tensor<32x32xf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 2}>>
      %119 = ttg.local_load %112 token %96 : !ttg.memdesc<32x64xf16, #shared, #smem, mutable> -> tensor<32x64xf16, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 2}>>
      %120 = tt.dot %118, %119, %115, inputPrecision = tf32 : tensor<32x32xf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 2}>> * tensor<32x64xf16, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 2}>> -> tensor<32x64xf32, #mma>
      %121 = arith.mulf %arg6, %107 : tensor<32xf32, #ttg.slice<{dim = 1, parent = #mma}>>
      %122 = "tt.reduce"(%111) <{axis = 1 : i32}> ({
      ^bb0(%arg14: f32, %arg15: f32):
        %155 = arith.addf %arg14, %arg15 : f32
        tt.reduce.return %155 : f32
      }) : (tensor<32x32xf32, #mma>) -> tensor<32xf32, #ttg.slice<{dim = 1, parent = #mma}>>
      %123 = arith.addf %121, %122 : tensor<32xf32, #ttg.slice<{dim = 1, parent = #mma}>>
      %124 = arith.addi %arg8, %c1_i32 : i32
      %125 = arith.cmpi sge, %124, %c2_i32 : i32
      %126 = arith.select %125, %c0_i32, %124 : i32
      %127 = arith.addi %arg4, %c64_i32 : i32
      %128 = tt.splat %127 : i32 -> tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked}>>
      %129 = tt.splat %127 : i32 -> tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked2}>>
      %130 = arith.addi %128, %4 : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked}>>
      %131 = arith.addi %129, %2 : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked2}>>
      %132 = tt.expand_dims %130 {axis = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked}>> -> tensor<1x32xi32, #blocked>
      %133 = arith.muli %132, %cst_2 : tensor<1x32xi32, #blocked>
      %134 = tt.broadcast %133 : tensor<1x32xi32, #blocked> -> tensor<64x32xi32, #blocked>
      %135 = tt.addptr %34, %134 : tensor<64x32x!tt.ptr<f16>, #blocked>, tensor<64x32xi32, #blocked>
      %136 = arith.cmpi slt, %132, %cst_1 : tensor<1x32xi32, #blocked>
      %137 = tt.broadcast %136 : tensor<1x32xi1, #blocked> -> tensor<64x32xi1, #blocked>
      %138 = ttg.memdesc_index %36[%126] : !ttg.memdesc<2x64x32xf16, #shared1, #smem, mutable> -> !ttg.memdesc<64x32xf16, #shared1, #smem, mutable>
      %139 = tt.splat %88 : i1 -> tensor<64x32xi1, #blocked>
      %140 = arith.andi %139, %137 : tensor<64x32xi1, #blocked>
      %141 = ttg.async_copy_global_to_local %135, %138 mask %140 other %cst_8 {contiguity = 8 : i32} : tensor<64x32x!tt.ptr<f16>, #blocked> -> <64x32xf16, #shared1, #smem, mutable>
      %142 = ttg.async_commit_group tokens %141
      %143 = tt.expand_dims %131 {axis = 1 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked2}>> -> tensor<32x1xi32, #blocked2>
      %144 = arith.muli %143, %cst_6 : tensor<32x1xi32, #blocked2>
      %145 = tt.addptr %35, %144 : tensor<32x1x!tt.ptr<f16>, #blocked2>, tensor<32x1xi32, #blocked2>
      %146 = tt.broadcast %145 : tensor<32x1x!tt.ptr<f16>, #blocked2> -> tensor<32x64x!tt.ptr<f16>, #blocked2>
      %147 = tt.addptr %146, %21 : tensor<32x64x!tt.ptr<f16>, #blocked2>, tensor<32x64xi32, #blocked2>
      %148 = arith.cmpi slt, %143, %cst_4 : tensor<32x1xi32, #blocked2>
      %149 = tt.broadcast %148 : tensor<32x1xi1, #blocked2> -> tensor<32x64xi1, #blocked2>
      %150 = ttg.memdesc_index %37[%126] : !ttg.memdesc<2x32x64xf16, #shared, #smem, mutable> -> !ttg.memdesc<32x64xf16, #shared, #smem, mutable>
      %151 = tt.splat %88 : i1 -> tensor<32x64xi1, #blocked2>
      %152 = arith.andi %151, %149 : tensor<32x64xi1, #blocked2>
      %153 = ttg.async_copy_global_to_local %147, %150 mask %152 other %cst_7 {contiguity = 8 : i32} : tensor<32x64x!tt.ptr<f16>, #blocked2> -> <32x64xf16, #shared, #smem, mutable>
      %154 = ttg.async_commit_group tokens %153
      scf.yield %105, %123, %120, %126, %91, %arg11, %142, %arg13, %154 : tensor<32xf32, #ttg.slice<{dim = 1, parent = #mma}>>, tensor<32xf32, #ttg.slice<{dim = 1, parent = #mma}>>, tensor<32x64xf32, #mma>, i32, i32, !ttg.async.token, !ttg.async.token, !ttg.async.token, !ttg.async.token
    }
    %79 = ttg.async_wait {num = 0 : i32}
    ttg.local_dealloc %37 : !ttg.memdesc<2x32x64xf16, #shared, #smem, mutable>
    ttg.local_dealloc %36 : !ttg.memdesc<2x64x32xf16, #shared1, #smem, mutable>
    %80 = tt.expand_dims %78#1 {axis = 1 : i32} : tensor<32xf32, #ttg.slice<{dim = 1, parent = #mma}>> -> tensor<32x1xf32, #mma>
    %81 = tt.broadcast %80 : tensor<32x1xf32, #mma> -> tensor<32x64xf32, #mma>
    %82 = arith.divf %78#2, %81 : tensor<32x64xf32, #mma>
    %83 = tt.splat %arg3 : !tt.ptr<f32> -> tensor<32x1x!tt.ptr<f32>, #blocked1>
    %84 = tt.addptr %83, %13 : tensor<32x1x!tt.ptr<f32>, #blocked1>, tensor<32x1xi32, #blocked1>
    %85 = tt.broadcast %84 : tensor<32x1x!tt.ptr<f32>, #blocked1> -> tensor<32x64x!tt.ptr<f32>, #blocked1>
    %86 = tt.addptr %85, %22 : tensor<32x64x!tt.ptr<f32>, #blocked1>, tensor<32x64xi32, #blocked1>
    %87 = ttg.convert_layout %82 : tensor<32x64xf32, #mma> -> tensor<32x64xf32, #blocked1>
    tt.store %86, %87, %27 : tensor<32x64x!tt.ptr<f32>, #blocked1>
    tt.return
  }
}
