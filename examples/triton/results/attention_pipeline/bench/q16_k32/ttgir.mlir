#blocked = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [4, 8], warpsPerCTA = [4, 1], order = [1, 0]}>
#blocked1 = #ttg.blocked<{sizePerThread = [8, 1], threadsPerWarp = [8, 4], warpsPerCTA = [1, 4], order = [0, 1]}>
#blocked2 = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [2, 16], warpsPerCTA = [4, 1], order = [1, 0]}>
#mma = #ttg.nvidia_mma<{versionMajor = 2, versionMinor = 0, warpsPerCTA = [1, 4], instrShape = [16, 8]}>
#shared = #ttg.swizzled_shared<{vec = 8, perPhase = 1, maxPhase = 8, order = [1, 0]}>
#shared1 = #ttg.swizzled_shared<{vec = 8, perPhase = 1, maxPhase = 8, order = [0, 1]}>
#shared2 = #ttg.swizzled_shared<{vec = 8, perPhase = 2, maxPhase = 4, order = [1, 0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:89", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @attention(%arg0: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %arg1: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %arg2: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %arg3: !tt.ptr<f32> {tt.divisibility = 16 : i32}) attributes {noinline = false} {
    %cst = arith.constant dense<1024> : tensor<1x32xi32, #mma>
    %cst_0 = arith.constant dense<1024> : tensor<32x1xi32, #blocked>
    %cst_1 = arith.constant dense<64> : tensor<32x1xi32, #blocked>
    %cst_2 = arith.constant dense<0.000000e+00> : tensor<16x32xf32, #mma>
    %cst_3 = arith.constant dense<1024> : tensor<1x32xi32, #blocked1>
    %cst_4 = arith.constant dense<64> : tensor<1x32xi32, #blocked1>
    %cst_5 = arith.constant dense<1024> : tensor<16x1xi32, #blocked2>
    %cst_6 = arith.constant dense<1024> : tensor<16x1xi32, #blocked>
    %cst_7 = arith.constant dense<64> : tensor<16x1xi32, #blocked2>
    %cst_8 = arith.constant dense<64> : tensor<16x1xi32, #blocked>
    %c16_i32 = arith.constant 16 : i32
    %cst_9 = arith.constant dense<0.000000e+00> : tensor<16x64xf16, #blocked>
    %cst_10 = arith.constant dense<0.000000e+00> : tensor<64x32xf16, #blocked1>
    %cst_11 = arith.constant dense<0.000000e+00> : tensor<32x64xf16, #blocked>
    %c32_i32 = arith.constant 32 : i32
    %c1024_i32 = arith.constant 1024 : i32
    %c0_i32 = arith.constant 0 : i32
    %cst_12 = arith.constant dense<0xFF800000> : tensor<16xf32, #ttg.slice<{dim = 1, parent = #mma}>>
    %cst_13 = arith.constant dense<0.000000e+00> : tensor<16xf32, #ttg.slice<{dim = 1, parent = #mma}>>
    %cst_14 = arith.constant dense<0.000000e+00> : tensor<16x64xf32, #mma>
    %cst_15 = arith.constant dense<0.180336878> : tensor<16x32xf32, #mma>
    %cst_16 = arith.constant dense<0xFF800000> : tensor<16x32xf32, #mma>
    %c-1_i32 = arith.constant -1 : i32
    %c1_i32 = arith.constant 1 : i32
    %c2_i32 = arith.constant 2 : i32
    %cst_17 = arith.constant dense<32> : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked1}>>
    %cst_18 = arith.constant dense<32> : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked}>>
    %c960_i32 = arith.constant 960 : i32
    %c64_i32 = arith.constant 64 : i32
    %0 = tt.get_program_id x : i32
    %1 = arith.muli %0, %c16_i32 : i32
    %2 = tt.make_range {end = 16 : i32, start = 0 : i32} : tensor<16xi32, #ttg.slice<{dim = 1, parent = #blocked}>>
    %3 = tt.make_range {end = 16 : i32, start = 0 : i32} : tensor<16xi32, #ttg.slice<{dim = 1, parent = #blocked2}>>
    %4 = tt.splat %1 : i32 -> tensor<16xi32, #ttg.slice<{dim = 1, parent = #blocked}>>
    %5 = tt.splat %1 : i32 -> tensor<16xi32, #ttg.slice<{dim = 1, parent = #blocked2}>>
    %6 = arith.addi %4, %2 : tensor<16xi32, #ttg.slice<{dim = 1, parent = #blocked}>>
    %7 = arith.addi %5, %3 : tensor<16xi32, #ttg.slice<{dim = 1, parent = #blocked2}>>
    %8 = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked1}>>
    %9 = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #mma}>>
    %10 = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked}>>
    %11 = tt.expand_dims %6 {axis = 1 : i32} : tensor<16xi32, #ttg.slice<{dim = 1, parent = #blocked}>> -> tensor<16x1xi32, #blocked>
    %12 = tt.expand_dims %7 {axis = 1 : i32} : tensor<16xi32, #ttg.slice<{dim = 1, parent = #blocked2}>> -> tensor<16x1xi32, #blocked2>
    %13 = arith.muli %11, %cst_8 : tensor<16x1xi32, #blocked>
    %14 = arith.muli %12, %cst_7 : tensor<16x1xi32, #blocked2>
    %15 = tt.splat %arg0 : !tt.ptr<f16> -> tensor<16x1x!tt.ptr<f16>, #blocked>
    %16 = tt.addptr %15, %13 : tensor<16x1x!tt.ptr<f16>, #blocked>, tensor<16x1xi32, #blocked>
    %17 = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 0, parent = #blocked}>>
    %18 = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 0, parent = #blocked2}>>
    %19 = tt.expand_dims %17 {axis = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 0, parent = #blocked}>> -> tensor<1x64xi32, #blocked>
    %20 = tt.expand_dims %18 {axis = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 0, parent = #blocked2}>> -> tensor<1x64xi32, #blocked2>
    %21 = tt.broadcast %16 : tensor<16x1x!tt.ptr<f16>, #blocked> -> tensor<16x64x!tt.ptr<f16>, #blocked>
    %22 = tt.broadcast %19 : tensor<1x64xi32, #blocked> -> tensor<16x64xi32, #blocked>
    %23 = tt.broadcast %20 : tensor<1x64xi32, #blocked2> -> tensor<16x64xi32, #blocked2>
    %24 = tt.addptr %21, %22 : tensor<16x64x!tt.ptr<f16>, #blocked>, tensor<16x64xi32, #blocked>
    %25 = arith.cmpi slt, %11, %cst_6 : tensor<16x1xi32, #blocked>
    %26 = arith.cmpi slt, %12, %cst_5 : tensor<16x1xi32, #blocked2>
    %27 = tt.broadcast %25 : tensor<16x1xi1, #blocked> -> tensor<16x64xi1, #blocked>
    %28 = tt.broadcast %26 : tensor<16x1xi1, #blocked2> -> tensor<16x64xi1, #blocked2>
    %29 = tt.load %24, %27, %cst_9 : tensor<16x64x!tt.ptr<f16>, #blocked>
    %30 = ttg.local_alloc %29 : (tensor<16x64xf16, #blocked>) -> !ttg.memdesc<16x64xf16, #shared, #smem>
    %31 = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 1, parent = #blocked1}>>
    %32 = tt.expand_dims %31 {axis = 1 : i32} : tensor<64xi32, #ttg.slice<{dim = 1, parent = #blocked1}>> -> tensor<64x1xi32, #blocked1>
    %33 = tt.splat %arg1 : !tt.ptr<f16> -> tensor<64x1x!tt.ptr<f16>, #blocked1>
    %34 = tt.addptr %33, %32 : tensor<64x1x!tt.ptr<f16>, #blocked1>, tensor<64x1xi32, #blocked1>
    %35 = tt.broadcast %34 : tensor<64x1x!tt.ptr<f16>, #blocked1> -> tensor<64x32x!tt.ptr<f16>, #blocked1>
    %36 = tt.splat %arg2 : !tt.ptr<f16> -> tensor<32x1x!tt.ptr<f16>, #blocked>
    %37 = tt.broadcast %19 : tensor<1x64xi32, #blocked> -> tensor<32x64xi32, #blocked>
    %38 = ttg.local_alloc : () -> !ttg.memdesc<2x64x32xf16, #shared1, #smem, mutable>
    %39 = ttg.local_alloc : () -> !ttg.memdesc<2x32x64xf16, #shared, #smem, mutable>
    %40 = tt.expand_dims %8 {axis = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked1}>> -> tensor<1x32xi32, #blocked1>
    %41 = arith.muli %40, %cst_4 : tensor<1x32xi32, #blocked1>
    %42 = tt.broadcast %41 : tensor<1x32xi32, #blocked1> -> tensor<64x32xi32, #blocked1>
    %43 = tt.addptr %35, %42 : tensor<64x32x!tt.ptr<f16>, #blocked1>, tensor<64x32xi32, #blocked1>
    %44 = arith.cmpi slt, %40, %cst_3 : tensor<1x32xi32, #blocked1>
    %45 = tt.broadcast %44 : tensor<1x32xi1, #blocked1> -> tensor<64x32xi1, #blocked1>
    %46 = ttg.memdesc_index %38[%c0_i32] : !ttg.memdesc<2x64x32xf16, #shared1, #smem, mutable> -> !ttg.memdesc<64x32xf16, #shared1, #smem, mutable>
    %47 = ttg.async_copy_global_to_local %43, %46 mask %45 other %cst_10 {contiguity = 8 : i32} : tensor<64x32x!tt.ptr<f16>, #blocked1> -> <64x32xf16, #shared1, #smem, mutable>
    %48 = ttg.async_commit_group tokens %47
    %49 = tt.expand_dims %10 {axis = 1 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked}>> -> tensor<32x1xi32, #blocked>
    %50 = arith.muli %49, %cst_1 : tensor<32x1xi32, #blocked>
    %51 = tt.addptr %36, %50 : tensor<32x1x!tt.ptr<f16>, #blocked>, tensor<32x1xi32, #blocked>
    %52 = tt.broadcast %51 : tensor<32x1x!tt.ptr<f16>, #blocked> -> tensor<32x64x!tt.ptr<f16>, #blocked>
    %53 = tt.addptr %52, %37 : tensor<32x64x!tt.ptr<f16>, #blocked>, tensor<32x64xi32, #blocked>
    %54 = arith.cmpi slt, %49, %cst_0 : tensor<32x1xi32, #blocked>
    %55 = tt.broadcast %54 : tensor<32x1xi1, #blocked> -> tensor<32x64xi1, #blocked>
    %56 = ttg.memdesc_index %39[%c0_i32] : !ttg.memdesc<2x32x64xf16, #shared, #smem, mutable> -> !ttg.memdesc<32x64xf16, #shared, #smem, mutable>
    %57 = ttg.async_copy_global_to_local %53, %56 mask %55 other %cst_11 {contiguity = 8 : i32} : tensor<32x64x!tt.ptr<f16>, #blocked> -> <32x64xf16, #shared, #smem, mutable>
    %58 = ttg.async_commit_group tokens %57
    %59 = arith.addi %8, %cst_17 : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked1}>>
    %60 = arith.addi %10, %cst_18 : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked}>>
    %61 = tt.expand_dims %59 {axis = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked1}>> -> tensor<1x32xi32, #blocked1>
    %62 = arith.muli %61, %cst_4 : tensor<1x32xi32, #blocked1>
    %63 = tt.broadcast %62 : tensor<1x32xi32, #blocked1> -> tensor<64x32xi32, #blocked1>
    %64 = tt.addptr %35, %63 : tensor<64x32x!tt.ptr<f16>, #blocked1>, tensor<64x32xi32, #blocked1>
    %65 = arith.cmpi slt, %61, %cst_3 : tensor<1x32xi32, #blocked1>
    %66 = tt.broadcast %65 : tensor<1x32xi1, #blocked1> -> tensor<64x32xi1, #blocked1>
    %67 = ttg.memdesc_index %38[%c1_i32] : !ttg.memdesc<2x64x32xf16, #shared1, #smem, mutable> -> !ttg.memdesc<64x32xf16, #shared1, #smem, mutable>
    %68 = ttg.async_copy_global_to_local %64, %67 mask %66 other %cst_10 {contiguity = 8 : i32} : tensor<64x32x!tt.ptr<f16>, #blocked1> -> <64x32xf16, #shared1, #smem, mutable>
    %69 = ttg.async_commit_group tokens %68
    %70 = tt.expand_dims %60 {axis = 1 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked}>> -> tensor<32x1xi32, #blocked>
    %71 = arith.muli %70, %cst_1 : tensor<32x1xi32, #blocked>
    %72 = tt.addptr %36, %71 : tensor<32x1x!tt.ptr<f16>, #blocked>, tensor<32x1xi32, #blocked>
    %73 = tt.broadcast %72 : tensor<32x1x!tt.ptr<f16>, #blocked> -> tensor<32x64x!tt.ptr<f16>, #blocked>
    %74 = tt.addptr %73, %37 : tensor<32x64x!tt.ptr<f16>, #blocked>, tensor<32x64xi32, #blocked>
    %75 = arith.cmpi slt, %70, %cst_0 : tensor<32x1xi32, #blocked>
    %76 = tt.broadcast %75 : tensor<32x1xi1, #blocked> -> tensor<32x64xi1, #blocked>
    %77 = ttg.memdesc_index %39[%c1_i32] : !ttg.memdesc<2x32x64xf16, #shared, #smem, mutable> -> !ttg.memdesc<32x64xf16, #shared, #smem, mutable>
    %78 = ttg.async_copy_global_to_local %74, %77 mask %76 other %cst_11 {contiguity = 8 : i32} : tensor<32x64x!tt.ptr<f16>, #blocked> -> <32x64xf16, #shared, #smem, mutable>
    %79 = ttg.async_commit_group tokens %78
    %80:9 = scf.for %arg4 = %c0_i32 to %c1024_i32 step %c32_i32 iter_args(%arg5 = %cst_12, %arg6 = %cst_13, %arg7 = %cst_14, %arg8 = %c1_i32, %arg9 = %c-1_i32, %arg10 = %48, %arg11 = %69, %arg12 = %58, %arg13 = %79) -> (tensor<16xf32, #ttg.slice<{dim = 1, parent = #mma}>>, tensor<16xf32, #ttg.slice<{dim = 1, parent = #mma}>>, tensor<16x64xf32, #mma>, i32, i32, !ttg.async.token, !ttg.async.token, !ttg.async.token, !ttg.async.token)  : i32 {
      %90 = arith.cmpi slt, %arg4, %c960_i32 : i32
      %91 = arith.addi %arg9, %c1_i32 : i32
      %92 = arith.cmpi sge, %91, %c2_i32 : i32
      %93 = arith.select %92, %c0_i32, %91 : i32
      %94 = tt.splat %arg4 : i32 -> tensor<32xi32, #ttg.slice<{dim = 0, parent = #mma}>>
      %95 = arith.addi %94, %9 : tensor<32xi32, #ttg.slice<{dim = 0, parent = #mma}>>
      %96 = tt.expand_dims %95 {axis = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #mma}>> -> tensor<1x32xi32, #mma>
      %97 = arith.cmpi slt, %96, %cst : tensor<1x32xi32, #mma>
      %98 = ttg.async_wait %arg10, %arg12 {num = 2 : i32}
      %99 = ttg.memdesc_index %38[%93] : !ttg.memdesc<2x64x32xf16, #shared1, #smem, mutable> -> !ttg.memdesc<64x32xf16, #shared1, #smem, mutable>
      %100 = ttg.local_load %30 : !ttg.memdesc<16x64xf16, #shared, #smem> -> tensor<16x64xf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 2}>>
      %101 = ttg.local_load %99 token %98 : !ttg.memdesc<64x32xf16, #shared1, #smem, mutable> -> tensor<64x32xf16, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 2}>>
      %102 = tt.dot %100, %101, %cst_2, inputPrecision = tf32 : tensor<16x64xf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 2}>> * tensor<64x32xf16, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 2}>> -> tensor<16x32xf32, #mma>
      %103 = arith.mulf %102, %cst_15 : tensor<16x32xf32, #mma>
      %104 = tt.broadcast %97 : tensor<1x32xi1, #mma> -> tensor<16x32xi1, #mma>
      %105 = arith.select %104, %103, %cst_16 : tensor<16x32xi1, #mma>, tensor<16x32xf32, #mma>
      %106 = "tt.reduce"(%105) <{axis = 1 : i32}> ({
      ^bb0(%arg14: f32, %arg15: f32):
        %157 = arith.maxnumf %arg14, %arg15 : f32
        tt.reduce.return %157 : f32
      }) : (tensor<16x32xf32, #mma>) -> tensor<16xf32, #ttg.slice<{dim = 1, parent = #mma}>>
      %107 = arith.maxnumf %arg5, %106 : tensor<16xf32, #ttg.slice<{dim = 1, parent = #mma}>>
      %108 = arith.subf %arg5, %107 : tensor<16xf32, #ttg.slice<{dim = 1, parent = #mma}>>
      %109 = math.exp2 %108 : tensor<16xf32, #ttg.slice<{dim = 1, parent = #mma}>>
      %110 = tt.expand_dims %107 {axis = 1 : i32} : tensor<16xf32, #ttg.slice<{dim = 1, parent = #mma}>> -> tensor<16x1xf32, #mma>
      %111 = tt.broadcast %110 : tensor<16x1xf32, #mma> -> tensor<16x32xf32, #mma>
      %112 = arith.subf %105, %111 : tensor<16x32xf32, #mma>
      %113 = math.exp2 %112 : tensor<16x32xf32, #mma>
      %114 = ttg.memdesc_index %39[%93] : !ttg.memdesc<2x32x64xf16, #shared, #smem, mutable> -> !ttg.memdesc<32x64xf16, #shared, #smem, mutable>
      %115 = tt.expand_dims %109 {axis = 1 : i32} : tensor<16xf32, #ttg.slice<{dim = 1, parent = #mma}>> -> tensor<16x1xf32, #mma>
      %116 = tt.broadcast %115 : tensor<16x1xf32, #mma> -> tensor<16x64xf32, #mma>
      %117 = arith.mulf %arg7, %116 : tensor<16x64xf32, #mma>
      %118 = arith.truncf %113 : tensor<16x32xf32, #mma> to tensor<16x32xf16, #mma>
      %119 = ttg.local_alloc %118 : (tensor<16x32xf16, #mma>) -> !ttg.memdesc<16x32xf16, #shared2, #smem>
      %120 = ttg.local_load %119 : !ttg.memdesc<16x32xf16, #shared2, #smem> -> tensor<16x32xf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 2}>>
      %121 = ttg.local_load %114 token %98 : !ttg.memdesc<32x64xf16, #shared, #smem, mutable> -> tensor<32x64xf16, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 2}>>
      %122 = tt.dot %120, %121, %117, inputPrecision = tf32 : tensor<16x32xf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 2}>> * tensor<32x64xf16, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 2}>> -> tensor<16x64xf32, #mma>
      %123 = arith.mulf %arg6, %109 : tensor<16xf32, #ttg.slice<{dim = 1, parent = #mma}>>
      %124 = "tt.reduce"(%113) <{axis = 1 : i32}> ({
      ^bb0(%arg14: f32, %arg15: f32):
        %157 = arith.addf %arg14, %arg15 : f32
        tt.reduce.return %157 : f32
      }) : (tensor<16x32xf32, #mma>) -> tensor<16xf32, #ttg.slice<{dim = 1, parent = #mma}>>
      %125 = arith.addf %123, %124 : tensor<16xf32, #ttg.slice<{dim = 1, parent = #mma}>>
      %126 = arith.addi %arg8, %c1_i32 : i32
      %127 = arith.cmpi sge, %126, %c2_i32 : i32
      %128 = arith.select %127, %c0_i32, %126 : i32
      %129 = arith.addi %arg4, %c64_i32 : i32
      %130 = tt.splat %129 : i32 -> tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked1}>>
      %131 = tt.splat %129 : i32 -> tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked}>>
      %132 = arith.addi %130, %8 : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked1}>>
      %133 = arith.addi %131, %10 : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked}>>
      %134 = tt.expand_dims %132 {axis = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked1}>> -> tensor<1x32xi32, #blocked1>
      %135 = arith.muli %134, %cst_4 : tensor<1x32xi32, #blocked1>
      %136 = tt.broadcast %135 : tensor<1x32xi32, #blocked1> -> tensor<64x32xi32, #blocked1>
      %137 = tt.addptr %35, %136 : tensor<64x32x!tt.ptr<f16>, #blocked1>, tensor<64x32xi32, #blocked1>
      %138 = arith.cmpi slt, %134, %cst_3 : tensor<1x32xi32, #blocked1>
      %139 = tt.broadcast %138 : tensor<1x32xi1, #blocked1> -> tensor<64x32xi1, #blocked1>
      %140 = ttg.memdesc_index %38[%128] : !ttg.memdesc<2x64x32xf16, #shared1, #smem, mutable> -> !ttg.memdesc<64x32xf16, #shared1, #smem, mutable>
      %141 = tt.splat %90 : i1 -> tensor<64x32xi1, #blocked1>
      %142 = arith.andi %141, %139 : tensor<64x32xi1, #blocked1>
      %143 = ttg.async_copy_global_to_local %137, %140 mask %142 other %cst_10 {contiguity = 8 : i32} : tensor<64x32x!tt.ptr<f16>, #blocked1> -> <64x32xf16, #shared1, #smem, mutable>
      %144 = ttg.async_commit_group tokens %143
      %145 = tt.expand_dims %133 {axis = 1 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked}>> -> tensor<32x1xi32, #blocked>
      %146 = arith.muli %145, %cst_1 : tensor<32x1xi32, #blocked>
      %147 = tt.addptr %36, %146 : tensor<32x1x!tt.ptr<f16>, #blocked>, tensor<32x1xi32, #blocked>
      %148 = tt.broadcast %147 : tensor<32x1x!tt.ptr<f16>, #blocked> -> tensor<32x64x!tt.ptr<f16>, #blocked>
      %149 = tt.addptr %148, %37 : tensor<32x64x!tt.ptr<f16>, #blocked>, tensor<32x64xi32, #blocked>
      %150 = arith.cmpi slt, %145, %cst_0 : tensor<32x1xi32, #blocked>
      %151 = tt.broadcast %150 : tensor<32x1xi1, #blocked> -> tensor<32x64xi1, #blocked>
      %152 = ttg.memdesc_index %39[%128] : !ttg.memdesc<2x32x64xf16, #shared, #smem, mutable> -> !ttg.memdesc<32x64xf16, #shared, #smem, mutable>
      %153 = tt.splat %90 : i1 -> tensor<32x64xi1, #blocked>
      %154 = arith.andi %153, %151 : tensor<32x64xi1, #blocked>
      %155 = ttg.async_copy_global_to_local %149, %152 mask %154 other %cst_11 {contiguity = 8 : i32} : tensor<32x64x!tt.ptr<f16>, #blocked> -> <32x64xf16, #shared, #smem, mutable>
      %156 = ttg.async_commit_group tokens %155
      scf.yield %107, %125, %122, %128, %93, %arg11, %144, %arg13, %156 : tensor<16xf32, #ttg.slice<{dim = 1, parent = #mma}>>, tensor<16xf32, #ttg.slice<{dim = 1, parent = #mma}>>, tensor<16x64xf32, #mma>, i32, i32, !ttg.async.token, !ttg.async.token, !ttg.async.token, !ttg.async.token
    }
    %81 = ttg.async_wait {num = 0 : i32}
    ttg.local_dealloc %39 : !ttg.memdesc<2x32x64xf16, #shared, #smem, mutable>
    ttg.local_dealloc %38 : !ttg.memdesc<2x64x32xf16, #shared1, #smem, mutable>
    %82 = tt.expand_dims %80#1 {axis = 1 : i32} : tensor<16xf32, #ttg.slice<{dim = 1, parent = #mma}>> -> tensor<16x1xf32, #mma>
    %83 = tt.broadcast %82 : tensor<16x1xf32, #mma> -> tensor<16x64xf32, #mma>
    %84 = arith.divf %80#2, %83 : tensor<16x64xf32, #mma>
    %85 = tt.splat %arg3 : !tt.ptr<f32> -> tensor<16x1x!tt.ptr<f32>, #blocked2>
    %86 = tt.addptr %85, %14 : tensor<16x1x!tt.ptr<f32>, #blocked2>, tensor<16x1xi32, #blocked2>
    %87 = tt.broadcast %86 : tensor<16x1x!tt.ptr<f32>, #blocked2> -> tensor<16x64x!tt.ptr<f32>, #blocked2>
    %88 = tt.addptr %87, %23 : tensor<16x64x!tt.ptr<f32>, #blocked2>, tensor<16x64xi32, #blocked2>
    %89 = ttg.convert_layout %84 : tensor<16x64xf32, #mma> -> tensor<16x64xf32, #blocked2>
    tt.store %88, %89, %28 : tensor<16x64x!tt.ptr<f32>, #blocked2>
    tt.return
  }
}
