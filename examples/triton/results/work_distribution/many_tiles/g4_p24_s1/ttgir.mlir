#blocked = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [4, 8], warpsPerCTA = [4, 1], order = [1, 0]}>
#blocked1 = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [8, 4], warpsPerCTA = [4, 1], order = [1, 0]}>
#blocked2 = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [2, 16], warpsPerCTA = [4, 1], order = [1, 0]}>
#mma = #ttg.nvidia_mma<{versionMajor = 2, versionMinor = 0, warpsPerCTA = [1, 4], instrShape = [16, 8]}>
#shared = #ttg.swizzled_shared<{vec = 8, perPhase = 2, maxPhase = 4, order = [1, 0]}>
#shared1 = #ttg.swizzled_shared<{vec = 8, perPhase = 1, maxPhase = 8, order = [1, 0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:89", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @matmul(%arg0: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %arg1: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %arg2: !tt.ptr<f32> {tt.divisibility = 16 : i32}) attributes {noinline = false} {
    %cst = arith.constant dense<0.000000e+00> : tensor<32x64xf32, #mma>
    %c512_i32 = arith.constant 512 : i32
    %c1_i32 = arith.constant 1 : i32
    %cst_0 = arith.constant dense<0.000000e+00> : tensor<32x64xf16, #blocked>
    %cst_1 = arith.constant dense<0.000000e+00> : tensor<32x32xf16, #blocked1>
    %c32_i32 = arith.constant 32 : i32
    %c64_i32 = arith.constant 64 : i32
    %c4_i32 = arith.constant 4 : i32
    %c1048576_i32 = arith.constant 1048576 : i32
    %cst_2 = arith.constant dense<1024> : tensor<1x64xi32, #blocked>
    %cst_3 = arith.constant dense<1024> : tensor<1x64xi32, #blocked2>
    %cst_4 = arith.constant dense<512> : tensor<1x32xi32, #blocked1>
    %cst_5 = arith.constant dense<1024> : tensor<32x1xi32, #blocked1>
    %cst_6 = arith.constant dense<1024> : tensor<32x1xi32, #blocked>
    %cst_7 = arith.constant dense<1024> : tensor<32x1xi32, #blocked2>
    %cst_8 = arith.constant dense<512> : tensor<32x1xi32, #blocked1>
    %cst_9 = arith.constant dense<512> : tensor<32x1xi32, #blocked>
    %c-1_i32 = arith.constant -1 : i32
    %c0_i32 = arith.constant 0 : i32
    %c2_i32 = arith.constant 2 : i32
    %0 = tt.get_program_id y : i32
    %1 = tt.get_program_id x : i32
    %2 = tt.get_num_programs x : i32
    %3 = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked1}>>
    %4 = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked1}>>
    %5 = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked}>>
    %6 = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked2}>>
    %7 = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 0, parent = #blocked}>>
    %8 = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 0, parent = #blocked2}>>
    %9 = arith.muli %0, %c512_i32 : i32
    %10 = arith.addi %0, %c1_i32 : i32
    %11 = arith.muli %10, %c512_i32 : i32
    %12 = tt.splat %arg0 : !tt.ptr<f16> -> tensor<32x1x!tt.ptr<f16>, #blocked1>
    %13 = tt.splat %arg1 : !tt.ptr<f16> -> tensor<32x1x!tt.ptr<f16>, #blocked>
    %14 = arith.muli %0, %c1048576_i32 : i32
    %15 = tt.addptr %arg2, %14 : !tt.ptr<f32>, i32
    %16 = tt.splat %15 : !tt.ptr<f32> -> tensor<32x1x!tt.ptr<f32>, #blocked2>
    scf.for %arg3 = %1 to %c512_i32 step %2  : i32 {
      %17 = arith.divsi %arg3, %c64_i32 : i32
      %18 = arith.muli %17, %c4_i32 : i32
      %19 = arith.subi %c32_i32, %18 : i32
      %20 = arith.minsi %19, %c4_i32 : i32
      %21 = arith.remsi %arg3, %c64_i32 : i32
      %22 = arith.remsi %21, %20 : i32
      %23 = arith.addi %18, %22 : i32
      %24 = arith.divsi %21, %20 : i32
      %25 = arith.muli %23, %c32_i32 : i32
      %26 = tt.splat %25 : i32 -> tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked1}>>
      %27 = tt.splat %25 : i32 -> tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked2}>>
      %28 = arith.addi %26, %3 : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked1}>>
      %29 = arith.addi %27, %6 : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked2}>>
      %30 = arith.muli %24, %c64_i32 : i32
      %31 = tt.splat %30 : i32 -> tensor<64xi32, #ttg.slice<{dim = 0, parent = #blocked}>>
      %32 = tt.splat %30 : i32 -> tensor<64xi32, #ttg.slice<{dim = 0, parent = #blocked2}>>
      %33 = arith.addi %31, %7 : tensor<64xi32, #ttg.slice<{dim = 0, parent = #blocked}>>
      %34 = arith.addi %32, %8 : tensor<64xi32, #ttg.slice<{dim = 0, parent = #blocked2}>>
      %35 = tt.expand_dims %28 {axis = 1 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked1}>> -> tensor<32x1xi32, #blocked1>
      %36 = arith.muli %35, %cst_8 : tensor<32x1xi32, #blocked1>
      %37 = tt.addptr %12, %36 : tensor<32x1x!tt.ptr<f16>, #blocked1>, tensor<32x1xi32, #blocked1>
      %38 = tt.broadcast %37 : tensor<32x1x!tt.ptr<f16>, #blocked1> -> tensor<32x32x!tt.ptr<f16>, #blocked1>
      %39 = arith.cmpi slt, %35, %cst_5 : tensor<32x1xi32, #blocked1>
      %40 = tt.broadcast %39 : tensor<32x1xi1, #blocked1> -> tensor<32x32xi1, #blocked1>
      %41 = tt.expand_dims %33 {axis = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 0, parent = #blocked}>> -> tensor<1x64xi32, #blocked>
      %42 = tt.broadcast %41 : tensor<1x64xi32, #blocked> -> tensor<32x64xi32, #blocked>
      %43 = arith.cmpi slt, %41, %cst_2 : tensor<1x64xi32, #blocked>
      %44 = tt.broadcast %43 : tensor<1x64xi1, #blocked> -> tensor<32x64xi1, #blocked>
      %45 = ttg.local_alloc : () -> !ttg.memdesc<2x32x32xf16, #shared, #smem, mutable>
      %46 = ttg.local_alloc : () -> !ttg.memdesc<2x32x64xf16, #shared1, #smem, mutable>
      %47 = arith.cmpi slt, %9, %11 : i32
      %48 = tt.splat %9 : i32 -> tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked1}>>
      %49 = tt.splat %9 : i32 -> tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked}>>
      %50 = arith.addi %48, %4 : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked1}>>
      %51 = arith.addi %49, %5 : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked}>>
      %52 = tt.expand_dims %50 {axis = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked1}>> -> tensor<1x32xi32, #blocked1>
      %53 = tt.broadcast %52 : tensor<1x32xi32, #blocked1> -> tensor<32x32xi32, #blocked1>
      %54 = tt.addptr %38, %53 : tensor<32x32x!tt.ptr<f16>, #blocked1>, tensor<32x32xi32, #blocked1>
      %55 = arith.cmpi slt, %52, %cst_4 : tensor<1x32xi32, #blocked1>
      %56 = tt.broadcast %55 : tensor<1x32xi1, #blocked1> -> tensor<32x32xi1, #blocked1>
      %57 = arith.andi %40, %56 : tensor<32x32xi1, #blocked1>
      %58 = ttg.memdesc_index %45[%c0_i32] : !ttg.memdesc<2x32x32xf16, #shared, #smem, mutable> -> !ttg.memdesc<32x32xf16, #shared, #smem, mutable>
      %59 = tt.splat %47 : i1 -> tensor<32x32xi1, #blocked1>
      %60 = arith.andi %59, %57 : tensor<32x32xi1, #blocked1>
      %61 = ttg.async_copy_global_to_local %54, %58 mask %60 other %cst_1 {contiguity = 8 : i32} : tensor<32x32x!tt.ptr<f16>, #blocked1> -> <32x32xf16, #shared, #smem, mutable>
      %62 = ttg.async_commit_group tokens %61
      %63 = tt.expand_dims %51 {axis = 1 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked}>> -> tensor<32x1xi32, #blocked>
      %64 = arith.muli %63, %cst_6 : tensor<32x1xi32, #blocked>
      %65 = tt.addptr %13, %64 : tensor<32x1x!tt.ptr<f16>, #blocked>, tensor<32x1xi32, #blocked>
      %66 = tt.broadcast %65 : tensor<32x1x!tt.ptr<f16>, #blocked> -> tensor<32x64x!tt.ptr<f16>, #blocked>
      %67 = tt.addptr %66, %42 : tensor<32x64x!tt.ptr<f16>, #blocked>, tensor<32x64xi32, #blocked>
      %68 = arith.cmpi slt, %63, %cst_9 : tensor<32x1xi32, #blocked>
      %69 = tt.broadcast %68 : tensor<32x1xi1, #blocked> -> tensor<32x64xi1, #blocked>
      %70 = arith.andi %69, %44 : tensor<32x64xi1, #blocked>
      %71 = ttg.memdesc_index %46[%c0_i32] : !ttg.memdesc<2x32x64xf16, #shared1, #smem, mutable> -> !ttg.memdesc<32x64xf16, #shared1, #smem, mutable>
      %72 = tt.splat %47 : i1 -> tensor<32x64xi1, #blocked>
      %73 = arith.andi %72, %70 : tensor<32x64xi1, #blocked>
      %74 = ttg.async_copy_global_to_local %67, %71 mask %73 other %cst_0 {contiguity = 8 : i32} : tensor<32x64x!tt.ptr<f16>, #blocked> -> <32x64xf16, #shared1, #smem, mutable>
      %75 = ttg.async_commit_group tokens %74
      %76 = arith.addi %9, %c32_i32 : i32
      %77 = arith.cmpi slt, %76, %11 : i32
      %78 = tt.splat %76 : i32 -> tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked1}>>
      %79 = tt.splat %76 : i32 -> tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked}>>
      %80 = arith.addi %78, %4 : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked1}>>
      %81 = arith.addi %79, %5 : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked}>>
      %82 = tt.expand_dims %80 {axis = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked1}>> -> tensor<1x32xi32, #blocked1>
      %83 = tt.broadcast %82 : tensor<1x32xi32, #blocked1> -> tensor<32x32xi32, #blocked1>
      %84 = tt.addptr %38, %83 : tensor<32x32x!tt.ptr<f16>, #blocked1>, tensor<32x32xi32, #blocked1>
      %85 = arith.cmpi slt, %82, %cst_4 : tensor<1x32xi32, #blocked1>
      %86 = tt.broadcast %85 : tensor<1x32xi1, #blocked1> -> tensor<32x32xi1, #blocked1>
      %87 = arith.andi %40, %86 : tensor<32x32xi1, #blocked1>
      %88 = ttg.memdesc_index %45[%c1_i32] : !ttg.memdesc<2x32x32xf16, #shared, #smem, mutable> -> !ttg.memdesc<32x32xf16, #shared, #smem, mutable>
      %89 = tt.splat %77 : i1 -> tensor<32x32xi1, #blocked1>
      %90 = arith.andi %89, %87 : tensor<32x32xi1, #blocked1>
      %91 = ttg.async_copy_global_to_local %84, %88 mask %90 other %cst_1 {contiguity = 8 : i32} : tensor<32x32x!tt.ptr<f16>, #blocked1> -> <32x32xf16, #shared, #smem, mutable>
      %92 = ttg.async_commit_group tokens %91
      %93 = tt.expand_dims %81 {axis = 1 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked}>> -> tensor<32x1xi32, #blocked>
      %94 = arith.muli %93, %cst_6 : tensor<32x1xi32, #blocked>
      %95 = tt.addptr %13, %94 : tensor<32x1x!tt.ptr<f16>, #blocked>, tensor<32x1xi32, #blocked>
      %96 = tt.broadcast %95 : tensor<32x1x!tt.ptr<f16>, #blocked> -> tensor<32x64x!tt.ptr<f16>, #blocked>
      %97 = tt.addptr %96, %42 : tensor<32x64x!tt.ptr<f16>, #blocked>, tensor<32x64xi32, #blocked>
      %98 = arith.cmpi slt, %93, %cst_9 : tensor<32x1xi32, #blocked>
      %99 = tt.broadcast %98 : tensor<32x1xi1, #blocked> -> tensor<32x64xi1, #blocked>
      %100 = arith.andi %99, %44 : tensor<32x64xi1, #blocked>
      %101 = ttg.memdesc_index %46[%c1_i32] : !ttg.memdesc<2x32x64xf16, #shared1, #smem, mutable> -> !ttg.memdesc<32x64xf16, #shared1, #smem, mutable>
      %102 = tt.splat %77 : i1 -> tensor<32x64xi1, #blocked>
      %103 = arith.andi %102, %100 : tensor<32x64xi1, #blocked>
      %104 = ttg.async_copy_global_to_local %97, %101 mask %103 other %cst_0 {contiguity = 8 : i32} : tensor<32x64x!tt.ptr<f16>, #blocked> -> <32x64xf16, #shared1, #smem, mutable>
      %105 = ttg.async_commit_group tokens %104
      %106 = ttg.async_wait %62, %75 {num = 2 : i32}
      %107 = ttg.memdesc_subslice %58[0, 0] : !ttg.memdesc<32x32xf16, #shared, #smem, mutable> -> !ttg.memdesc<32x16xf16, #shared, #smem, mutable, 32x32>
      %108 = ttg.local_load %107 token %106 : !ttg.memdesc<32x16xf16, #shared, #smem, mutable, 32x32> -> tensor<32x16xf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 2}>>
      %109 = ttg.memdesc_subslice %71[0, 0] : !ttg.memdesc<32x64xf16, #shared1, #smem, mutable> -> !ttg.memdesc<16x64xf16, #shared1, #smem, mutable, 32x64>
      %110 = ttg.local_load %109 token %106 : !ttg.memdesc<16x64xf16, #shared1, #smem, mutable, 32x64> -> tensor<16x64xf16, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 2}>>
      %111:13 = scf.for %arg4 = %9 to %11 step %c32_i32 iter_args(%arg5 = %cst, %arg6 = %c1_i32, %arg7 = %c-1_i32, %arg8 = %62, %arg9 = %92, %arg10 = %75, %arg11 = %105, %arg12 = %58, %arg13 = %71, %arg14 = %106, %arg15 = %106, %arg16 = %108, %arg17 = %110) -> (tensor<32x64xf32, #mma>, i32, i32, !ttg.async.token, !ttg.async.token, !ttg.async.token, !ttg.async.token, !ttg.memdesc<32x32xf16, #shared, #smem, mutable>, !ttg.memdesc<32x64xf16, #shared1, #smem, mutable>, !ttg.async.token, !ttg.async.token, tensor<32x16xf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 2}>>, tensor<16x64xf16, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 2}>>)  : i32 {
        %126 = arith.subi %11, %c64_i32 : i32
        %127 = arith.cmpi slt, %arg4, %126 : i32
        %128 = arith.addi %arg7, %c1_i32 : i32
        %129 = arith.cmpi sge, %128, %c2_i32 : i32
        %130 = arith.select %129, %c0_i32, %128 : i32
        %131 = ttg.async_wait %arg8, %arg10 {num = 2 : i32}
        %132 = ttg.memdesc_subslice %arg12[0, 16] : !ttg.memdesc<32x32xf16, #shared, #smem, mutable> -> !ttg.memdesc<32x16xf16, #shared, #smem, mutable, 32x32>
        %133 = ttg.local_load %132 token %arg14 : !ttg.memdesc<32x16xf16, #shared, #smem, mutable, 32x32> -> tensor<32x16xf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 2}>>
        %134 = ttg.memdesc_subslice %arg13[16, 0] : !ttg.memdesc<32x64xf16, #shared1, #smem, mutable> -> !ttg.memdesc<16x64xf16, #shared1, #smem, mutable, 32x64>
        %135 = ttg.local_load %134 token %arg15 : !ttg.memdesc<16x64xf16, #shared1, #smem, mutable, 32x64> -> tensor<16x64xf16, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 2}>>
        %136 = tt.dot %arg16, %arg17, %arg5, inputPrecision = tf32 : tensor<32x16xf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 2}>> * tensor<16x64xf16, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 2}>> -> tensor<32x64xf32, #mma>
        %137 = arith.addi %arg6, %c1_i32 : i32
        %138 = arith.cmpi sge, %137, %c2_i32 : i32
        %139 = arith.select %138, %c0_i32, %137 : i32
        %140 = arith.addi %arg4, %c64_i32 : i32
        %141 = tt.splat %140 : i32 -> tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked1}>>
        %142 = tt.splat %140 : i32 -> tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked}>>
        %143 = arith.addi %141, %4 : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked1}>>
        %144 = arith.addi %142, %5 : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked}>>
        %145 = tt.expand_dims %143 {axis = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked1}>> -> tensor<1x32xi32, #blocked1>
        %146 = tt.broadcast %145 : tensor<1x32xi32, #blocked1> -> tensor<32x32xi32, #blocked1>
        %147 = tt.addptr %38, %146 : tensor<32x32x!tt.ptr<f16>, #blocked1>, tensor<32x32xi32, #blocked1>
        %148 = arith.cmpi slt, %145, %cst_4 : tensor<1x32xi32, #blocked1>
        %149 = tt.broadcast %148 : tensor<1x32xi1, #blocked1> -> tensor<32x32xi1, #blocked1>
        %150 = arith.andi %40, %149 : tensor<32x32xi1, #blocked1>
        %151 = ttg.memdesc_index %45[%139] : !ttg.memdesc<2x32x32xf16, #shared, #smem, mutable> -> !ttg.memdesc<32x32xf16, #shared, #smem, mutable>
        %152 = tt.splat %127 : i1 -> tensor<32x32xi1, #blocked1>
        %153 = arith.andi %152, %150 : tensor<32x32xi1, #blocked1>
        %154 = ttg.async_copy_global_to_local %147, %151 mask %153 other %cst_1 {contiguity = 8 : i32} : tensor<32x32x!tt.ptr<f16>, #blocked1> -> <32x32xf16, #shared, #smem, mutable>
        %155 = ttg.async_commit_group tokens %154
        %156 = tt.expand_dims %144 {axis = 1 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked}>> -> tensor<32x1xi32, #blocked>
        %157 = arith.muli %156, %cst_6 : tensor<32x1xi32, #blocked>
        %158 = tt.addptr %13, %157 : tensor<32x1x!tt.ptr<f16>, #blocked>, tensor<32x1xi32, #blocked>
        %159 = tt.broadcast %158 : tensor<32x1x!tt.ptr<f16>, #blocked> -> tensor<32x64x!tt.ptr<f16>, #blocked>
        %160 = tt.addptr %159, %42 : tensor<32x64x!tt.ptr<f16>, #blocked>, tensor<32x64xi32, #blocked>
        %161 = arith.cmpi slt, %156, %cst_9 : tensor<32x1xi32, #blocked>
        %162 = tt.broadcast %161 : tensor<32x1xi1, #blocked> -> tensor<32x64xi1, #blocked>
        %163 = arith.andi %162, %44 : tensor<32x64xi1, #blocked>
        %164 = ttg.memdesc_index %46[%139] : !ttg.memdesc<2x32x64xf16, #shared1, #smem, mutable> -> !ttg.memdesc<32x64xf16, #shared1, #smem, mutable>
        %165 = tt.splat %127 : i1 -> tensor<32x64xi1, #blocked>
        %166 = arith.andi %165, %163 : tensor<32x64xi1, #blocked>
        %167 = ttg.async_copy_global_to_local %160, %164 mask %166 other %cst_0 {contiguity = 8 : i32} : tensor<32x64x!tt.ptr<f16>, #blocked> -> <32x64xf16, #shared1, #smem, mutable>
        %168 = ttg.async_commit_group tokens %167
        %169 = arith.addi %130, %c1_i32 : i32
        %170 = arith.cmpi sge, %169, %c2_i32 : i32
        %171 = arith.select %170, %c0_i32, %169 : i32
        %172 = ttg.memdesc_index %45[%171] : !ttg.memdesc<2x32x32xf16, #shared, #smem, mutable> -> !ttg.memdesc<32x32xf16, #shared, #smem, mutable>
        %173 = ttg.memdesc_index %46[%171] : !ttg.memdesc<2x32x64xf16, #shared1, #smem, mutable> -> !ttg.memdesc<32x64xf16, #shared1, #smem, mutable>
        %174 = ttg.async_wait %arg9, %arg11 {num = 2 : i32}
        %175 = ttg.async_wait %arg9, %arg11 {num = 2 : i32}
        %176 = ttg.memdesc_subslice %172[0, 0] : !ttg.memdesc<32x32xf16, #shared, #smem, mutable> -> !ttg.memdesc<32x16xf16, #shared, #smem, mutable, 32x32>
        %177 = ttg.local_load %176 token %174 : !ttg.memdesc<32x16xf16, #shared, #smem, mutable, 32x32> -> tensor<32x16xf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 2}>>
        %178 = ttg.memdesc_subslice %173[0, 0] : !ttg.memdesc<32x64xf16, #shared1, #smem, mutable> -> !ttg.memdesc<16x64xf16, #shared1, #smem, mutable, 32x64>
        %179 = ttg.local_load %178 token %175 : !ttg.memdesc<16x64xf16, #shared1, #smem, mutable, 32x64> -> tensor<16x64xf16, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 2}>>
        %180 = tt.dot %133, %135, %136, inputPrecision = tf32 : tensor<32x16xf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 2}>> * tensor<16x64xf16, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 2}>> -> tensor<32x64xf32, #mma>
        scf.yield %180, %139, %130, %arg9, %155, %arg11, %168, %172, %173, %174, %175, %177, %179 : tensor<32x64xf32, #mma>, i32, i32, !ttg.async.token, !ttg.async.token, !ttg.async.token, !ttg.async.token, !ttg.memdesc<32x32xf16, #shared, #smem, mutable>, !ttg.memdesc<32x64xf16, #shared1, #smem, mutable>, !ttg.async.token, !ttg.async.token, tensor<32x16xf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 2}>>, tensor<16x64xf16, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 2}>>
      }
      %112 = ttg.async_wait {num = 0 : i32}
      ttg.local_dealloc %46 : !ttg.memdesc<2x32x64xf16, #shared1, #smem, mutable>
      ttg.local_dealloc %45 : !ttg.memdesc<2x32x32xf16, #shared, #smem, mutable>
      %113 = tt.expand_dims %29 {axis = 1 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked2}>> -> tensor<32x1xi32, #blocked2>
      %114 = arith.muli %113, %cst_7 : tensor<32x1xi32, #blocked2>
      %115 = tt.addptr %16, %114 : tensor<32x1x!tt.ptr<f32>, #blocked2>, tensor<32x1xi32, #blocked2>
      %116 = tt.expand_dims %34 {axis = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 0, parent = #blocked2}>> -> tensor<1x64xi32, #blocked2>
      %117 = tt.broadcast %115 : tensor<32x1x!tt.ptr<f32>, #blocked2> -> tensor<32x64x!tt.ptr<f32>, #blocked2>
      %118 = tt.broadcast %116 : tensor<1x64xi32, #blocked2> -> tensor<32x64xi32, #blocked2>
      %119 = tt.addptr %117, %118 : tensor<32x64x!tt.ptr<f32>, #blocked2>, tensor<32x64xi32, #blocked2>
      %120 = arith.cmpi slt, %113, %cst_7 : tensor<32x1xi32, #blocked2>
      %121 = arith.cmpi slt, %116, %cst_3 : tensor<1x64xi32, #blocked2>
      %122 = tt.broadcast %120 : tensor<32x1xi1, #blocked2> -> tensor<32x64xi1, #blocked2>
      %123 = tt.broadcast %121 : tensor<1x64xi1, #blocked2> -> tensor<32x64xi1, #blocked2>
      %124 = arith.andi %122, %123 : tensor<32x64xi1, #blocked2>
      %125 = ttg.convert_layout %111#0 : tensor<32x64xf32, #mma> -> tensor<32x64xf32, #blocked2>
      tt.store %119, %125, %124 : tensor<32x64x!tt.ptr<f32>, #blocked2>
    }
    tt.return
  }
}
