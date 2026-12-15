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
    %c1024_i32 = arith.constant 1024 : i32
    %cst_0 = arith.constant dense<0.000000e+00> : tensor<32x64xf16, #blocked>
    %cst_1 = arith.constant dense<0.000000e+00> : tensor<32x32xf16, #blocked1>
    %c2_i32 = arith.constant 2 : i32
    %c1_i32 = arith.constant 1 : i32
    %c32_i32 = arith.constant 32 : i32
    %c64_i32 = arith.constant 64 : i32
    %c0_i32 = arith.constant 0 : i32
    %c4096_i32 = arith.constant 4096 : i32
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
    %9 = arith.muli %0, %c1024_i32 : i32
    %10 = arith.addi %0, %c1_i32 : i32
    %11 = arith.muli %10, %c1024_i32 : i32
    %12 = tt.splat %arg0 : !tt.ptr<f16> -> tensor<32x1x!tt.ptr<f16>, #blocked1>
    %13 = tt.splat %arg1 : !tt.ptr<f16> -> tensor<32x1x!tt.ptr<f16>, #blocked>
    %14 = arith.muli %0, %c4096_i32 : i32
    %15 = tt.addptr %arg2, %14 : !tt.ptr<f32>, i32
    %16 = tt.splat %15 : !tt.ptr<f32> -> tensor<32x1x!tt.ptr<f32>, #blocked2>
    scf.for %arg3 = %1 to %c2_i32 step %2  : i32 {
      %17 = arith.subi %c2_i32, %arg3 : i32
      %18 = arith.minsi %17, %c1_i32 : i32
      %19 = arith.remsi %c0_i32, %18 : i32
      %20 = arith.addi %arg3, %19 : i32
      %21 = arith.divsi %c0_i32, %18 : i32
      %22 = arith.muli %20, %c32_i32 : i32
      %23 = tt.splat %22 : i32 -> tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked1}>>
      %24 = tt.splat %22 : i32 -> tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked2}>>
      %25 = arith.addi %23, %3 : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked1}>>
      %26 = arith.addi %24, %6 : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked2}>>
      %27 = arith.muli %21, %c64_i32 : i32
      %28 = tt.splat %27 : i32 -> tensor<64xi32, #ttg.slice<{dim = 0, parent = #blocked}>>
      %29 = tt.splat %27 : i32 -> tensor<64xi32, #ttg.slice<{dim = 0, parent = #blocked2}>>
      %30 = arith.addi %28, %7 : tensor<64xi32, #ttg.slice<{dim = 0, parent = #blocked}>>
      %31 = arith.addi %29, %8 : tensor<64xi32, #ttg.slice<{dim = 0, parent = #blocked2}>>
      %32 = tt.expand_dims %25 {axis = 1 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked1}>> -> tensor<32x1xi32, #blocked1>
      %33 = arith.muli %32, %cst_8 : tensor<32x1xi32, #blocked1>
      %34 = tt.addptr %12, %33 : tensor<32x1x!tt.ptr<f16>, #blocked1>, tensor<32x1xi32, #blocked1>
      %35 = tt.broadcast %34 : tensor<32x1x!tt.ptr<f16>, #blocked1> -> tensor<32x32x!tt.ptr<f16>, #blocked1>
      %36 = arith.cmpi slt, %32, %cst_5 : tensor<32x1xi32, #blocked1>
      %37 = tt.broadcast %36 : tensor<32x1xi1, #blocked1> -> tensor<32x32xi1, #blocked1>
      %38 = tt.expand_dims %30 {axis = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 0, parent = #blocked}>> -> tensor<1x64xi32, #blocked>
      %39 = tt.broadcast %38 : tensor<1x64xi32, #blocked> -> tensor<32x64xi32, #blocked>
      %40 = arith.cmpi slt, %38, %cst_2 : tensor<1x64xi32, #blocked>
      %41 = tt.broadcast %40 : tensor<1x64xi1, #blocked> -> tensor<32x64xi1, #blocked>
      %42 = ttg.local_alloc : () -> !ttg.memdesc<2x32x32xf16, #shared, #smem, mutable>
      %43 = ttg.local_alloc : () -> !ttg.memdesc<2x32x64xf16, #shared1, #smem, mutable>
      %44 = arith.cmpi slt, %9, %11 : i32
      %45 = tt.splat %9 : i32 -> tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked1}>>
      %46 = tt.splat %9 : i32 -> tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked}>>
      %47 = arith.addi %45, %4 : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked1}>>
      %48 = arith.addi %46, %5 : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked}>>
      %49 = tt.expand_dims %47 {axis = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked1}>> -> tensor<1x32xi32, #blocked1>
      %50 = tt.broadcast %49 : tensor<1x32xi32, #blocked1> -> tensor<32x32xi32, #blocked1>
      %51 = tt.addptr %35, %50 : tensor<32x32x!tt.ptr<f16>, #blocked1>, tensor<32x32xi32, #blocked1>
      %52 = arith.cmpi slt, %49, %cst_4 : tensor<1x32xi32, #blocked1>
      %53 = tt.broadcast %52 : tensor<1x32xi1, #blocked1> -> tensor<32x32xi1, #blocked1>
      %54 = arith.andi %37, %53 : tensor<32x32xi1, #blocked1>
      %55 = ttg.memdesc_index %42[%c0_i32] : !ttg.memdesc<2x32x32xf16, #shared, #smem, mutable> -> !ttg.memdesc<32x32xf16, #shared, #smem, mutable>
      %56 = tt.splat %44 : i1 -> tensor<32x32xi1, #blocked1>
      %57 = arith.andi %56, %54 : tensor<32x32xi1, #blocked1>
      %58 = ttg.async_copy_global_to_local %51, %55 mask %57 other %cst_1 {contiguity = 8 : i32} : tensor<32x32x!tt.ptr<f16>, #blocked1> -> <32x32xf16, #shared, #smem, mutable>
      %59 = ttg.async_commit_group tokens %58
      %60 = tt.expand_dims %48 {axis = 1 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked}>> -> tensor<32x1xi32, #blocked>
      %61 = arith.muli %60, %cst_6 : tensor<32x1xi32, #blocked>
      %62 = tt.addptr %13, %61 : tensor<32x1x!tt.ptr<f16>, #blocked>, tensor<32x1xi32, #blocked>
      %63 = tt.broadcast %62 : tensor<32x1x!tt.ptr<f16>, #blocked> -> tensor<32x64x!tt.ptr<f16>, #blocked>
      %64 = tt.addptr %63, %39 : tensor<32x64x!tt.ptr<f16>, #blocked>, tensor<32x64xi32, #blocked>
      %65 = arith.cmpi slt, %60, %cst_9 : tensor<32x1xi32, #blocked>
      %66 = tt.broadcast %65 : tensor<32x1xi1, #blocked> -> tensor<32x64xi1, #blocked>
      %67 = arith.andi %66, %41 : tensor<32x64xi1, #blocked>
      %68 = ttg.memdesc_index %43[%c0_i32] : !ttg.memdesc<2x32x64xf16, #shared1, #smem, mutable> -> !ttg.memdesc<32x64xf16, #shared1, #smem, mutable>
      %69 = tt.splat %44 : i1 -> tensor<32x64xi1, #blocked>
      %70 = arith.andi %69, %67 : tensor<32x64xi1, #blocked>
      %71 = ttg.async_copy_global_to_local %64, %68 mask %70 other %cst_0 {contiguity = 8 : i32} : tensor<32x64x!tt.ptr<f16>, #blocked> -> <32x64xf16, #shared1, #smem, mutable>
      %72 = ttg.async_commit_group tokens %71
      %73 = arith.addi %9, %c32_i32 : i32
      %74 = arith.cmpi slt, %73, %11 : i32
      %75 = tt.splat %73 : i32 -> tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked1}>>
      %76 = tt.splat %73 : i32 -> tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked}>>
      %77 = arith.addi %75, %4 : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked1}>>
      %78 = arith.addi %76, %5 : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked}>>
      %79 = tt.expand_dims %77 {axis = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked1}>> -> tensor<1x32xi32, #blocked1>
      %80 = tt.broadcast %79 : tensor<1x32xi32, #blocked1> -> tensor<32x32xi32, #blocked1>
      %81 = tt.addptr %35, %80 : tensor<32x32x!tt.ptr<f16>, #blocked1>, tensor<32x32xi32, #blocked1>
      %82 = arith.cmpi slt, %79, %cst_4 : tensor<1x32xi32, #blocked1>
      %83 = tt.broadcast %82 : tensor<1x32xi1, #blocked1> -> tensor<32x32xi1, #blocked1>
      %84 = arith.andi %37, %83 : tensor<32x32xi1, #blocked1>
      %85 = ttg.memdesc_index %42[%c1_i32] : !ttg.memdesc<2x32x32xf16, #shared, #smem, mutable> -> !ttg.memdesc<32x32xf16, #shared, #smem, mutable>
      %86 = tt.splat %74 : i1 -> tensor<32x32xi1, #blocked1>
      %87 = arith.andi %86, %84 : tensor<32x32xi1, #blocked1>
      %88 = ttg.async_copy_global_to_local %81, %85 mask %87 other %cst_1 {contiguity = 8 : i32} : tensor<32x32x!tt.ptr<f16>, #blocked1> -> <32x32xf16, #shared, #smem, mutable>
      %89 = ttg.async_commit_group tokens %88
      %90 = tt.expand_dims %78 {axis = 1 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked}>> -> tensor<32x1xi32, #blocked>
      %91 = arith.muli %90, %cst_6 : tensor<32x1xi32, #blocked>
      %92 = tt.addptr %13, %91 : tensor<32x1x!tt.ptr<f16>, #blocked>, tensor<32x1xi32, #blocked>
      %93 = tt.broadcast %92 : tensor<32x1x!tt.ptr<f16>, #blocked> -> tensor<32x64x!tt.ptr<f16>, #blocked>
      %94 = tt.addptr %93, %39 : tensor<32x64x!tt.ptr<f16>, #blocked>, tensor<32x64xi32, #blocked>
      %95 = arith.cmpi slt, %90, %cst_9 : tensor<32x1xi32, #blocked>
      %96 = tt.broadcast %95 : tensor<32x1xi1, #blocked> -> tensor<32x64xi1, #blocked>
      %97 = arith.andi %96, %41 : tensor<32x64xi1, #blocked>
      %98 = ttg.memdesc_index %43[%c1_i32] : !ttg.memdesc<2x32x64xf16, #shared1, #smem, mutable> -> !ttg.memdesc<32x64xf16, #shared1, #smem, mutable>
      %99 = tt.splat %74 : i1 -> tensor<32x64xi1, #blocked>
      %100 = arith.andi %99, %97 : tensor<32x64xi1, #blocked>
      %101 = ttg.async_copy_global_to_local %94, %98 mask %100 other %cst_0 {contiguity = 8 : i32} : tensor<32x64x!tt.ptr<f16>, #blocked> -> <32x64xf16, #shared1, #smem, mutable>
      %102 = ttg.async_commit_group tokens %101
      %103 = ttg.async_wait %59, %72 {num = 2 : i32}
      %104 = ttg.memdesc_subslice %55[0, 0] : !ttg.memdesc<32x32xf16, #shared, #smem, mutable> -> !ttg.memdesc<32x16xf16, #shared, #smem, mutable, 32x32>
      %105 = ttg.local_load %104 token %103 : !ttg.memdesc<32x16xf16, #shared, #smem, mutable, 32x32> -> tensor<32x16xf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 2}>>
      %106 = ttg.memdesc_subslice %68[0, 0] : !ttg.memdesc<32x64xf16, #shared1, #smem, mutable> -> !ttg.memdesc<16x64xf16, #shared1, #smem, mutable, 32x64>
      %107 = ttg.local_load %106 token %103 : !ttg.memdesc<16x64xf16, #shared1, #smem, mutable, 32x64> -> tensor<16x64xf16, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 2}>>
      %108:13 = scf.for %arg4 = %9 to %11 step %c32_i32 iter_args(%arg5 = %cst, %arg6 = %c1_i32, %arg7 = %c-1_i32, %arg8 = %59, %arg9 = %89, %arg10 = %72, %arg11 = %102, %arg12 = %55, %arg13 = %68, %arg14 = %103, %arg15 = %103, %arg16 = %105, %arg17 = %107) -> (tensor<32x64xf32, #mma>, i32, i32, !ttg.async.token, !ttg.async.token, !ttg.async.token, !ttg.async.token, !ttg.memdesc<32x32xf16, #shared, #smem, mutable>, !ttg.memdesc<32x64xf16, #shared1, #smem, mutable>, !ttg.async.token, !ttg.async.token, tensor<32x16xf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 2}>>, tensor<16x64xf16, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 2}>>)  : i32 {
        %123 = arith.subi %11, %c64_i32 : i32
        %124 = arith.cmpi slt, %arg4, %123 : i32
        %125 = arith.addi %arg7, %c1_i32 : i32
        %126 = arith.cmpi sge, %125, %c2_i32 : i32
        %127 = arith.select %126, %c0_i32, %125 : i32
        %128 = ttg.async_wait %arg8, %arg10 {num = 2 : i32}
        %129 = ttg.memdesc_subslice %arg12[0, 16] : !ttg.memdesc<32x32xf16, #shared, #smem, mutable> -> !ttg.memdesc<32x16xf16, #shared, #smem, mutable, 32x32>
        %130 = ttg.local_load %129 token %arg14 : !ttg.memdesc<32x16xf16, #shared, #smem, mutable, 32x32> -> tensor<32x16xf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 2}>>
        %131 = ttg.memdesc_subslice %arg13[16, 0] : !ttg.memdesc<32x64xf16, #shared1, #smem, mutable> -> !ttg.memdesc<16x64xf16, #shared1, #smem, mutable, 32x64>
        %132 = ttg.local_load %131 token %arg15 : !ttg.memdesc<16x64xf16, #shared1, #smem, mutable, 32x64> -> tensor<16x64xf16, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 2}>>
        %133 = tt.dot %arg16, %arg17, %arg5, inputPrecision = tf32 : tensor<32x16xf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 2}>> * tensor<16x64xf16, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 2}>> -> tensor<32x64xf32, #mma>
        %134 = arith.addi %arg6, %c1_i32 : i32
        %135 = arith.cmpi sge, %134, %c2_i32 : i32
        %136 = arith.select %135, %c0_i32, %134 : i32
        %137 = arith.addi %arg4, %c64_i32 : i32
        %138 = tt.splat %137 : i32 -> tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked1}>>
        %139 = tt.splat %137 : i32 -> tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked}>>
        %140 = arith.addi %138, %4 : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked1}>>
        %141 = arith.addi %139, %5 : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked}>>
        %142 = tt.expand_dims %140 {axis = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked1}>> -> tensor<1x32xi32, #blocked1>
        %143 = tt.broadcast %142 : tensor<1x32xi32, #blocked1> -> tensor<32x32xi32, #blocked1>
        %144 = tt.addptr %35, %143 : tensor<32x32x!tt.ptr<f16>, #blocked1>, tensor<32x32xi32, #blocked1>
        %145 = arith.cmpi slt, %142, %cst_4 : tensor<1x32xi32, #blocked1>
        %146 = tt.broadcast %145 : tensor<1x32xi1, #blocked1> -> tensor<32x32xi1, #blocked1>
        %147 = arith.andi %37, %146 : tensor<32x32xi1, #blocked1>
        %148 = ttg.memdesc_index %42[%136] : !ttg.memdesc<2x32x32xf16, #shared, #smem, mutable> -> !ttg.memdesc<32x32xf16, #shared, #smem, mutable>
        %149 = tt.splat %124 : i1 -> tensor<32x32xi1, #blocked1>
        %150 = arith.andi %149, %147 : tensor<32x32xi1, #blocked1>
        %151 = ttg.async_copy_global_to_local %144, %148 mask %150 other %cst_1 {contiguity = 8 : i32} : tensor<32x32x!tt.ptr<f16>, #blocked1> -> <32x32xf16, #shared, #smem, mutable>
        %152 = ttg.async_commit_group tokens %151
        %153 = tt.expand_dims %141 {axis = 1 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked}>> -> tensor<32x1xi32, #blocked>
        %154 = arith.muli %153, %cst_6 : tensor<32x1xi32, #blocked>
        %155 = tt.addptr %13, %154 : tensor<32x1x!tt.ptr<f16>, #blocked>, tensor<32x1xi32, #blocked>
        %156 = tt.broadcast %155 : tensor<32x1x!tt.ptr<f16>, #blocked> -> tensor<32x64x!tt.ptr<f16>, #blocked>
        %157 = tt.addptr %156, %39 : tensor<32x64x!tt.ptr<f16>, #blocked>, tensor<32x64xi32, #blocked>
        %158 = arith.cmpi slt, %153, %cst_9 : tensor<32x1xi32, #blocked>
        %159 = tt.broadcast %158 : tensor<32x1xi1, #blocked> -> tensor<32x64xi1, #blocked>
        %160 = arith.andi %159, %41 : tensor<32x64xi1, #blocked>
        %161 = ttg.memdesc_index %43[%136] : !ttg.memdesc<2x32x64xf16, #shared1, #smem, mutable> -> !ttg.memdesc<32x64xf16, #shared1, #smem, mutable>
        %162 = tt.splat %124 : i1 -> tensor<32x64xi1, #blocked>
        %163 = arith.andi %162, %160 : tensor<32x64xi1, #blocked>
        %164 = ttg.async_copy_global_to_local %157, %161 mask %163 other %cst_0 {contiguity = 8 : i32} : tensor<32x64x!tt.ptr<f16>, #blocked> -> <32x64xf16, #shared1, #smem, mutable>
        %165 = ttg.async_commit_group tokens %164
        %166 = arith.addi %127, %c1_i32 : i32
        %167 = arith.cmpi sge, %166, %c2_i32 : i32
        %168 = arith.select %167, %c0_i32, %166 : i32
        %169 = ttg.memdesc_index %42[%168] : !ttg.memdesc<2x32x32xf16, #shared, #smem, mutable> -> !ttg.memdesc<32x32xf16, #shared, #smem, mutable>
        %170 = ttg.memdesc_index %43[%168] : !ttg.memdesc<2x32x64xf16, #shared1, #smem, mutable> -> !ttg.memdesc<32x64xf16, #shared1, #smem, mutable>
        %171 = ttg.async_wait %arg9, %arg11 {num = 2 : i32}
        %172 = ttg.async_wait %arg9, %arg11 {num = 2 : i32}
        %173 = ttg.memdesc_subslice %169[0, 0] : !ttg.memdesc<32x32xf16, #shared, #smem, mutable> -> !ttg.memdesc<32x16xf16, #shared, #smem, mutable, 32x32>
        %174 = ttg.local_load %173 token %171 : !ttg.memdesc<32x16xf16, #shared, #smem, mutable, 32x32> -> tensor<32x16xf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 2}>>
        %175 = ttg.memdesc_subslice %170[0, 0] : !ttg.memdesc<32x64xf16, #shared1, #smem, mutable> -> !ttg.memdesc<16x64xf16, #shared1, #smem, mutable, 32x64>
        %176 = ttg.local_load %175 token %172 : !ttg.memdesc<16x64xf16, #shared1, #smem, mutable, 32x64> -> tensor<16x64xf16, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 2}>>
        %177 = tt.dot %130, %132, %133, inputPrecision = tf32 : tensor<32x16xf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 2}>> * tensor<16x64xf16, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 2}>> -> tensor<32x64xf32, #mma>
        scf.yield %177, %136, %127, %arg9, %152, %arg11, %165, %169, %170, %171, %172, %174, %176 : tensor<32x64xf32, #mma>, i32, i32, !ttg.async.token, !ttg.async.token, !ttg.async.token, !ttg.async.token, !ttg.memdesc<32x32xf16, #shared, #smem, mutable>, !ttg.memdesc<32x64xf16, #shared1, #smem, mutable>, !ttg.async.token, !ttg.async.token, tensor<32x16xf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 2}>>, tensor<16x64xf16, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 2}>>
      }
      %109 = ttg.async_wait {num = 0 : i32}
      ttg.local_dealloc %43 : !ttg.memdesc<2x32x64xf16, #shared1, #smem, mutable>
      ttg.local_dealloc %42 : !ttg.memdesc<2x32x32xf16, #shared, #smem, mutable>
      %110 = tt.expand_dims %26 {axis = 1 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked2}>> -> tensor<32x1xi32, #blocked2>
      %111 = arith.muli %110, %cst_7 : tensor<32x1xi32, #blocked2>
      %112 = tt.addptr %16, %111 : tensor<32x1x!tt.ptr<f32>, #blocked2>, tensor<32x1xi32, #blocked2>
      %113 = tt.expand_dims %31 {axis = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 0, parent = #blocked2}>> -> tensor<1x64xi32, #blocked2>
      %114 = tt.broadcast %112 : tensor<32x1x!tt.ptr<f32>, #blocked2> -> tensor<32x64x!tt.ptr<f32>, #blocked2>
      %115 = tt.broadcast %113 : tensor<1x64xi32, #blocked2> -> tensor<32x64xi32, #blocked2>
      %116 = tt.addptr %114, %115 : tensor<32x64x!tt.ptr<f32>, #blocked2>, tensor<32x64xi32, #blocked2>
      %117 = arith.cmpi slt, %110, %cst_7 : tensor<32x1xi32, #blocked2>
      %118 = arith.cmpi slt, %113, %cst_3 : tensor<1x64xi32, #blocked2>
      %119 = tt.broadcast %117 : tensor<32x1xi1, #blocked2> -> tensor<32x64xi1, #blocked2>
      %120 = tt.broadcast %118 : tensor<1x64xi1, #blocked2> -> tensor<32x64xi1, #blocked2>
      %121 = arith.andi %119, %120 : tensor<32x64xi1, #blocked2>
      %122 = ttg.convert_layout %108#0 : tensor<32x64xf32, #mma> -> tensor<32x64xf32, #blocked2>
      tt.store %116, %122, %121 : tensor<32x64x!tt.ptr<f32>, #blocked2>
    }
    tt.return
  }
}
