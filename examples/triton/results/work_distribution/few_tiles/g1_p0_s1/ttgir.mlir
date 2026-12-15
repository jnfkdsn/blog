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
    %c4096_i32 = arith.constant 4096 : i32
    %cst_0 = arith.constant dense<0.000000e+00> : tensor<32x64xf16, #blocked>
    %cst_1 = arith.constant dense<0.000000e+00> : tensor<32x32xf16, #blocked1>
    %c2_i32 = arith.constant 2 : i32
    %c1_i32 = arith.constant 1 : i32
    %c32_i32 = arith.constant 32 : i32
    %c64_i32 = arith.constant 64 : i32
    %c0_i32 = arith.constant 0 : i32
    %cst_2 = arith.constant dense<64> : tensor<1x64xi32, #blocked>
    %cst_3 = arith.constant dense<64> : tensor<1x64xi32, #blocked2>
    %cst_4 = arith.constant dense<4096> : tensor<1x32xi32, #blocked1>
    %cst_5 = arith.constant dense<64> : tensor<32x1xi32, #blocked1>
    %cst_6 = arith.constant dense<64> : tensor<32x1xi32, #blocked>
    %cst_7 = arith.constant dense<64> : tensor<32x1xi32, #blocked2>
    %cst_8 = arith.constant dense<4096> : tensor<32x1xi32, #blocked1>
    %cst_9 = arith.constant dense<4096> : tensor<32x1xi32, #blocked>
    %c-1_i32 = arith.constant -1 : i32
    %0 = tt.get_program_id y : i32
    %1 = tt.get_program_id x : i32
    %2 = tt.get_num_programs x : i32
    %3 = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked1}>>
    %4 = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked1}>>
    %5 = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked}>>
    %6 = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked2}>>
    %7 = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 0, parent = #blocked}>>
    %8 = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 0, parent = #blocked2}>>
    %9 = arith.muli %0, %c4096_i32 : i32
    %10 = arith.addi %0, %c1_i32 : i32
    %11 = arith.muli %10, %c4096_i32 : i32
    %12 = tt.splat %arg0 : !tt.ptr<f16> -> tensor<32x1x!tt.ptr<f16>, #blocked1>
    %13 = tt.splat %arg1 : !tt.ptr<f16> -> tensor<32x1x!tt.ptr<f16>, #blocked>
    %14 = tt.addptr %arg2, %9 : !tt.ptr<f32>, i32
    %15 = tt.splat %14 : !tt.ptr<f32> -> tensor<32x1x!tt.ptr<f32>, #blocked2>
    scf.for %arg3 = %1 to %c2_i32 step %2  : i32 {
      %16 = arith.subi %c2_i32, %arg3 : i32
      %17 = arith.minsi %16, %c1_i32 : i32
      %18 = arith.remsi %c0_i32, %17 : i32
      %19 = arith.addi %arg3, %18 : i32
      %20 = arith.divsi %c0_i32, %17 : i32
      %21 = arith.muli %19, %c32_i32 : i32
      %22 = tt.splat %21 : i32 -> tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked1}>>
      %23 = tt.splat %21 : i32 -> tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked2}>>
      %24 = arith.addi %22, %3 : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked1}>>
      %25 = arith.addi %23, %6 : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked2}>>
      %26 = arith.muli %20, %c64_i32 : i32
      %27 = tt.splat %26 : i32 -> tensor<64xi32, #ttg.slice<{dim = 0, parent = #blocked}>>
      %28 = tt.splat %26 : i32 -> tensor<64xi32, #ttg.slice<{dim = 0, parent = #blocked2}>>
      %29 = arith.addi %27, %7 : tensor<64xi32, #ttg.slice<{dim = 0, parent = #blocked}>>
      %30 = arith.addi %28, %8 : tensor<64xi32, #ttg.slice<{dim = 0, parent = #blocked2}>>
      %31 = tt.expand_dims %24 {axis = 1 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked1}>> -> tensor<32x1xi32, #blocked1>
      %32 = arith.muli %31, %cst_8 : tensor<32x1xi32, #blocked1>
      %33 = tt.addptr %12, %32 : tensor<32x1x!tt.ptr<f16>, #blocked1>, tensor<32x1xi32, #blocked1>
      %34 = tt.broadcast %33 : tensor<32x1x!tt.ptr<f16>, #blocked1> -> tensor<32x32x!tt.ptr<f16>, #blocked1>
      %35 = arith.cmpi slt, %31, %cst_5 : tensor<32x1xi32, #blocked1>
      %36 = tt.broadcast %35 : tensor<32x1xi1, #blocked1> -> tensor<32x32xi1, #blocked1>
      %37 = tt.expand_dims %29 {axis = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 0, parent = #blocked}>> -> tensor<1x64xi32, #blocked>
      %38 = tt.broadcast %37 : tensor<1x64xi32, #blocked> -> tensor<32x64xi32, #blocked>
      %39 = arith.cmpi slt, %37, %cst_2 : tensor<1x64xi32, #blocked>
      %40 = tt.broadcast %39 : tensor<1x64xi1, #blocked> -> tensor<32x64xi1, #blocked>
      %41 = ttg.local_alloc : () -> !ttg.memdesc<2x32x32xf16, #shared, #smem, mutable>
      %42 = ttg.local_alloc : () -> !ttg.memdesc<2x32x64xf16, #shared1, #smem, mutable>
      %43 = arith.cmpi slt, %9, %11 : i32
      %44 = tt.splat %9 : i32 -> tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked1}>>
      %45 = tt.splat %9 : i32 -> tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked}>>
      %46 = arith.addi %44, %4 : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked1}>>
      %47 = arith.addi %45, %5 : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked}>>
      %48 = tt.expand_dims %46 {axis = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked1}>> -> tensor<1x32xi32, #blocked1>
      %49 = tt.broadcast %48 : tensor<1x32xi32, #blocked1> -> tensor<32x32xi32, #blocked1>
      %50 = tt.addptr %34, %49 : tensor<32x32x!tt.ptr<f16>, #blocked1>, tensor<32x32xi32, #blocked1>
      %51 = arith.cmpi slt, %48, %cst_4 : tensor<1x32xi32, #blocked1>
      %52 = tt.broadcast %51 : tensor<1x32xi1, #blocked1> -> tensor<32x32xi1, #blocked1>
      %53 = arith.andi %36, %52 : tensor<32x32xi1, #blocked1>
      %54 = ttg.memdesc_index %41[%c0_i32] : !ttg.memdesc<2x32x32xf16, #shared, #smem, mutable> -> !ttg.memdesc<32x32xf16, #shared, #smem, mutable>
      %55 = tt.splat %43 : i1 -> tensor<32x32xi1, #blocked1>
      %56 = arith.andi %55, %53 : tensor<32x32xi1, #blocked1>
      %57 = ttg.async_copy_global_to_local %50, %54 mask %56 other %cst_1 {contiguity = 8 : i32} : tensor<32x32x!tt.ptr<f16>, #blocked1> -> <32x32xf16, #shared, #smem, mutable>
      %58 = ttg.async_commit_group tokens %57
      %59 = tt.expand_dims %47 {axis = 1 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked}>> -> tensor<32x1xi32, #blocked>
      %60 = arith.muli %59, %cst_6 : tensor<32x1xi32, #blocked>
      %61 = tt.addptr %13, %60 : tensor<32x1x!tt.ptr<f16>, #blocked>, tensor<32x1xi32, #blocked>
      %62 = tt.broadcast %61 : tensor<32x1x!tt.ptr<f16>, #blocked> -> tensor<32x64x!tt.ptr<f16>, #blocked>
      %63 = tt.addptr %62, %38 : tensor<32x64x!tt.ptr<f16>, #blocked>, tensor<32x64xi32, #blocked>
      %64 = arith.cmpi slt, %59, %cst_9 : tensor<32x1xi32, #blocked>
      %65 = tt.broadcast %64 : tensor<32x1xi1, #blocked> -> tensor<32x64xi1, #blocked>
      %66 = arith.andi %65, %40 : tensor<32x64xi1, #blocked>
      %67 = ttg.memdesc_index %42[%c0_i32] : !ttg.memdesc<2x32x64xf16, #shared1, #smem, mutable> -> !ttg.memdesc<32x64xf16, #shared1, #smem, mutable>
      %68 = tt.splat %43 : i1 -> tensor<32x64xi1, #blocked>
      %69 = arith.andi %68, %66 : tensor<32x64xi1, #blocked>
      %70 = ttg.async_copy_global_to_local %63, %67 mask %69 other %cst_0 {contiguity = 8 : i32} : tensor<32x64x!tt.ptr<f16>, #blocked> -> <32x64xf16, #shared1, #smem, mutable>
      %71 = ttg.async_commit_group tokens %70
      %72 = arith.addi %9, %c32_i32 : i32
      %73 = arith.cmpi slt, %72, %11 : i32
      %74 = tt.splat %72 : i32 -> tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked1}>>
      %75 = tt.splat %72 : i32 -> tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked}>>
      %76 = arith.addi %74, %4 : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked1}>>
      %77 = arith.addi %75, %5 : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked}>>
      %78 = tt.expand_dims %76 {axis = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked1}>> -> tensor<1x32xi32, #blocked1>
      %79 = tt.broadcast %78 : tensor<1x32xi32, #blocked1> -> tensor<32x32xi32, #blocked1>
      %80 = tt.addptr %34, %79 : tensor<32x32x!tt.ptr<f16>, #blocked1>, tensor<32x32xi32, #blocked1>
      %81 = arith.cmpi slt, %78, %cst_4 : tensor<1x32xi32, #blocked1>
      %82 = tt.broadcast %81 : tensor<1x32xi1, #blocked1> -> tensor<32x32xi1, #blocked1>
      %83 = arith.andi %36, %82 : tensor<32x32xi1, #blocked1>
      %84 = ttg.memdesc_index %41[%c1_i32] : !ttg.memdesc<2x32x32xf16, #shared, #smem, mutable> -> !ttg.memdesc<32x32xf16, #shared, #smem, mutable>
      %85 = tt.splat %73 : i1 -> tensor<32x32xi1, #blocked1>
      %86 = arith.andi %85, %83 : tensor<32x32xi1, #blocked1>
      %87 = ttg.async_copy_global_to_local %80, %84 mask %86 other %cst_1 {contiguity = 8 : i32} : tensor<32x32x!tt.ptr<f16>, #blocked1> -> <32x32xf16, #shared, #smem, mutable>
      %88 = ttg.async_commit_group tokens %87
      %89 = tt.expand_dims %77 {axis = 1 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked}>> -> tensor<32x1xi32, #blocked>
      %90 = arith.muli %89, %cst_6 : tensor<32x1xi32, #blocked>
      %91 = tt.addptr %13, %90 : tensor<32x1x!tt.ptr<f16>, #blocked>, tensor<32x1xi32, #blocked>
      %92 = tt.broadcast %91 : tensor<32x1x!tt.ptr<f16>, #blocked> -> tensor<32x64x!tt.ptr<f16>, #blocked>
      %93 = tt.addptr %92, %38 : tensor<32x64x!tt.ptr<f16>, #blocked>, tensor<32x64xi32, #blocked>
      %94 = arith.cmpi slt, %89, %cst_9 : tensor<32x1xi32, #blocked>
      %95 = tt.broadcast %94 : tensor<32x1xi1, #blocked> -> tensor<32x64xi1, #blocked>
      %96 = arith.andi %95, %40 : tensor<32x64xi1, #blocked>
      %97 = ttg.memdesc_index %42[%c1_i32] : !ttg.memdesc<2x32x64xf16, #shared1, #smem, mutable> -> !ttg.memdesc<32x64xf16, #shared1, #smem, mutable>
      %98 = tt.splat %73 : i1 -> tensor<32x64xi1, #blocked>
      %99 = arith.andi %98, %96 : tensor<32x64xi1, #blocked>
      %100 = ttg.async_copy_global_to_local %93, %97 mask %99 other %cst_0 {contiguity = 8 : i32} : tensor<32x64x!tt.ptr<f16>, #blocked> -> <32x64xf16, #shared1, #smem, mutable>
      %101 = ttg.async_commit_group tokens %100
      %102 = ttg.async_wait %58, %71 {num = 2 : i32}
      %103 = ttg.memdesc_subslice %54[0, 0] : !ttg.memdesc<32x32xf16, #shared, #smem, mutable> -> !ttg.memdesc<32x16xf16, #shared, #smem, mutable, 32x32>
      %104 = ttg.local_load %103 token %102 : !ttg.memdesc<32x16xf16, #shared, #smem, mutable, 32x32> -> tensor<32x16xf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 2}>>
      %105 = ttg.memdesc_subslice %67[0, 0] : !ttg.memdesc<32x64xf16, #shared1, #smem, mutable> -> !ttg.memdesc<16x64xf16, #shared1, #smem, mutable, 32x64>
      %106 = ttg.local_load %105 token %102 : !ttg.memdesc<16x64xf16, #shared1, #smem, mutable, 32x64> -> tensor<16x64xf16, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 2}>>
      %107:13 = scf.for %arg4 = %9 to %11 step %c32_i32 iter_args(%arg5 = %cst, %arg6 = %c1_i32, %arg7 = %c-1_i32, %arg8 = %58, %arg9 = %88, %arg10 = %71, %arg11 = %101, %arg12 = %54, %arg13 = %67, %arg14 = %102, %arg15 = %102, %arg16 = %104, %arg17 = %106) -> (tensor<32x64xf32, #mma>, i32, i32, !ttg.async.token, !ttg.async.token, !ttg.async.token, !ttg.async.token, !ttg.memdesc<32x32xf16, #shared, #smem, mutable>, !ttg.memdesc<32x64xf16, #shared1, #smem, mutable>, !ttg.async.token, !ttg.async.token, tensor<32x16xf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 2}>>, tensor<16x64xf16, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 2}>>)  : i32 {
        %122 = arith.subi %11, %c64_i32 : i32
        %123 = arith.cmpi slt, %arg4, %122 : i32
        %124 = arith.addi %arg7, %c1_i32 : i32
        %125 = arith.cmpi sge, %124, %c2_i32 : i32
        %126 = arith.select %125, %c0_i32, %124 : i32
        %127 = ttg.async_wait %arg8, %arg10 {num = 2 : i32}
        %128 = ttg.memdesc_subslice %arg12[0, 16] : !ttg.memdesc<32x32xf16, #shared, #smem, mutable> -> !ttg.memdesc<32x16xf16, #shared, #smem, mutable, 32x32>
        %129 = ttg.local_load %128 token %arg14 : !ttg.memdesc<32x16xf16, #shared, #smem, mutable, 32x32> -> tensor<32x16xf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 2}>>
        %130 = ttg.memdesc_subslice %arg13[16, 0] : !ttg.memdesc<32x64xf16, #shared1, #smem, mutable> -> !ttg.memdesc<16x64xf16, #shared1, #smem, mutable, 32x64>
        %131 = ttg.local_load %130 token %arg15 : !ttg.memdesc<16x64xf16, #shared1, #smem, mutable, 32x64> -> tensor<16x64xf16, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 2}>>
        %132 = tt.dot %arg16, %arg17, %arg5, inputPrecision = tf32 : tensor<32x16xf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 2}>> * tensor<16x64xf16, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 2}>> -> tensor<32x64xf32, #mma>
        %133 = arith.addi %arg6, %c1_i32 : i32
        %134 = arith.cmpi sge, %133, %c2_i32 : i32
        %135 = arith.select %134, %c0_i32, %133 : i32
        %136 = arith.addi %arg4, %c64_i32 : i32
        %137 = tt.splat %136 : i32 -> tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked1}>>
        %138 = tt.splat %136 : i32 -> tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked}>>
        %139 = arith.addi %137, %4 : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked1}>>
        %140 = arith.addi %138, %5 : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked}>>
        %141 = tt.expand_dims %139 {axis = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked1}>> -> tensor<1x32xi32, #blocked1>
        %142 = tt.broadcast %141 : tensor<1x32xi32, #blocked1> -> tensor<32x32xi32, #blocked1>
        %143 = tt.addptr %34, %142 : tensor<32x32x!tt.ptr<f16>, #blocked1>, tensor<32x32xi32, #blocked1>
        %144 = arith.cmpi slt, %141, %cst_4 : tensor<1x32xi32, #blocked1>
        %145 = tt.broadcast %144 : tensor<1x32xi1, #blocked1> -> tensor<32x32xi1, #blocked1>
        %146 = arith.andi %36, %145 : tensor<32x32xi1, #blocked1>
        %147 = ttg.memdesc_index %41[%135] : !ttg.memdesc<2x32x32xf16, #shared, #smem, mutable> -> !ttg.memdesc<32x32xf16, #shared, #smem, mutable>
        %148 = tt.splat %123 : i1 -> tensor<32x32xi1, #blocked1>
        %149 = arith.andi %148, %146 : tensor<32x32xi1, #blocked1>
        %150 = ttg.async_copy_global_to_local %143, %147 mask %149 other %cst_1 {contiguity = 8 : i32} : tensor<32x32x!tt.ptr<f16>, #blocked1> -> <32x32xf16, #shared, #smem, mutable>
        %151 = ttg.async_commit_group tokens %150
        %152 = tt.expand_dims %140 {axis = 1 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked}>> -> tensor<32x1xi32, #blocked>
        %153 = arith.muli %152, %cst_6 : tensor<32x1xi32, #blocked>
        %154 = tt.addptr %13, %153 : tensor<32x1x!tt.ptr<f16>, #blocked>, tensor<32x1xi32, #blocked>
        %155 = tt.broadcast %154 : tensor<32x1x!tt.ptr<f16>, #blocked> -> tensor<32x64x!tt.ptr<f16>, #blocked>
        %156 = tt.addptr %155, %38 : tensor<32x64x!tt.ptr<f16>, #blocked>, tensor<32x64xi32, #blocked>
        %157 = arith.cmpi slt, %152, %cst_9 : tensor<32x1xi32, #blocked>
        %158 = tt.broadcast %157 : tensor<32x1xi1, #blocked> -> tensor<32x64xi1, #blocked>
        %159 = arith.andi %158, %40 : tensor<32x64xi1, #blocked>
        %160 = ttg.memdesc_index %42[%135] : !ttg.memdesc<2x32x64xf16, #shared1, #smem, mutable> -> !ttg.memdesc<32x64xf16, #shared1, #smem, mutable>
        %161 = tt.splat %123 : i1 -> tensor<32x64xi1, #blocked>
        %162 = arith.andi %161, %159 : tensor<32x64xi1, #blocked>
        %163 = ttg.async_copy_global_to_local %156, %160 mask %162 other %cst_0 {contiguity = 8 : i32} : tensor<32x64x!tt.ptr<f16>, #blocked> -> <32x64xf16, #shared1, #smem, mutable>
        %164 = ttg.async_commit_group tokens %163
        %165 = arith.addi %126, %c1_i32 : i32
        %166 = arith.cmpi sge, %165, %c2_i32 : i32
        %167 = arith.select %166, %c0_i32, %165 : i32
        %168 = ttg.memdesc_index %41[%167] : !ttg.memdesc<2x32x32xf16, #shared, #smem, mutable> -> !ttg.memdesc<32x32xf16, #shared, #smem, mutable>
        %169 = ttg.memdesc_index %42[%167] : !ttg.memdesc<2x32x64xf16, #shared1, #smem, mutable> -> !ttg.memdesc<32x64xf16, #shared1, #smem, mutable>
        %170 = ttg.async_wait %arg9, %arg11 {num = 2 : i32}
        %171 = ttg.async_wait %arg9, %arg11 {num = 2 : i32}
        %172 = ttg.memdesc_subslice %168[0, 0] : !ttg.memdesc<32x32xf16, #shared, #smem, mutable> -> !ttg.memdesc<32x16xf16, #shared, #smem, mutable, 32x32>
        %173 = ttg.local_load %172 token %170 : !ttg.memdesc<32x16xf16, #shared, #smem, mutable, 32x32> -> tensor<32x16xf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 2}>>
        %174 = ttg.memdesc_subslice %169[0, 0] : !ttg.memdesc<32x64xf16, #shared1, #smem, mutable> -> !ttg.memdesc<16x64xf16, #shared1, #smem, mutable, 32x64>
        %175 = ttg.local_load %174 token %171 : !ttg.memdesc<16x64xf16, #shared1, #smem, mutable, 32x64> -> tensor<16x64xf16, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 2}>>
        %176 = tt.dot %129, %131, %132, inputPrecision = tf32 : tensor<32x16xf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 2}>> * tensor<16x64xf16, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 2}>> -> tensor<32x64xf32, #mma>
        scf.yield %176, %135, %126, %arg9, %151, %arg11, %164, %168, %169, %170, %171, %173, %175 : tensor<32x64xf32, #mma>, i32, i32, !ttg.async.token, !ttg.async.token, !ttg.async.token, !ttg.async.token, !ttg.memdesc<32x32xf16, #shared, #smem, mutable>, !ttg.memdesc<32x64xf16, #shared1, #smem, mutable>, !ttg.async.token, !ttg.async.token, tensor<32x16xf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 2}>>, tensor<16x64xf16, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 2}>>
      }
      %108 = ttg.async_wait {num = 0 : i32}
      ttg.local_dealloc %42 : !ttg.memdesc<2x32x64xf16, #shared1, #smem, mutable>
      ttg.local_dealloc %41 : !ttg.memdesc<2x32x32xf16, #shared, #smem, mutable>
      %109 = tt.expand_dims %25 {axis = 1 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked2}>> -> tensor<32x1xi32, #blocked2>
      %110 = arith.muli %109, %cst_7 : tensor<32x1xi32, #blocked2>
      %111 = tt.addptr %15, %110 : tensor<32x1x!tt.ptr<f32>, #blocked2>, tensor<32x1xi32, #blocked2>
      %112 = tt.expand_dims %30 {axis = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 0, parent = #blocked2}>> -> tensor<1x64xi32, #blocked2>
      %113 = tt.broadcast %111 : tensor<32x1x!tt.ptr<f32>, #blocked2> -> tensor<32x64x!tt.ptr<f32>, #blocked2>
      %114 = tt.broadcast %112 : tensor<1x64xi32, #blocked2> -> tensor<32x64xi32, #blocked2>
      %115 = tt.addptr %113, %114 : tensor<32x64x!tt.ptr<f32>, #blocked2>, tensor<32x64xi32, #blocked2>
      %116 = arith.cmpi slt, %109, %cst_7 : tensor<32x1xi32, #blocked2>
      %117 = arith.cmpi slt, %112, %cst_3 : tensor<1x64xi32, #blocked2>
      %118 = tt.broadcast %116 : tensor<32x1xi1, #blocked2> -> tensor<32x64xi1, #blocked2>
      %119 = tt.broadcast %117 : tensor<1x64xi1, #blocked2> -> tensor<32x64xi1, #blocked2>
      %120 = arith.andi %118, %119 : tensor<32x64xi1, #blocked2>
      %121 = ttg.convert_layout %107#0 : tensor<32x64xf32, #mma> -> tensor<32x64xf32, #blocked2>
      tt.store %115, %121, %120 : tensor<32x64x!tt.ptr<f32>, #blocked2>
    }
    tt.return
  }
}
