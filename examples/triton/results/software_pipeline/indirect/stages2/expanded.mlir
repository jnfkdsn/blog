#blocked = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [8, 4], warpsPerCTA = [4, 1], order = [1, 0]}>
#blocked1 = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [4, 8], warpsPerCTA = [4, 1], order = [1, 0]}>
#mma = #ttg.nvidia_mma<{versionMajor = 2, versionMinor = 0, warpsPerCTA = [2, 2], instrShape = [16, 8]}>
#shared = #ttg.swizzled_shared<{vec = 8, perPhase = 2, maxPhase = 4, order = [1, 0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:89", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @gather_tiles(%arg0: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %arg1: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %arg2: !tt.ptr<i32> {tt.divisibility = 16 : i32}, %arg3: !tt.ptr<f32> {tt.divisibility = 16 : i32}, %arg4: i32) attributes {noinline = false} {
    %c-1_i32 = arith.constant -1 : i32
    %cst = arith.constant dense<256> : tensor<32x1xi32, #blocked>
    %cst_0 = arith.constant dense<32> : tensor<32x1xi32, #blocked1>
    %cst_1 = arith.constant dense<32> : tensor<32x1xi32, #blocked>
    %c0_i32 = arith.constant 0 : i32
    %c1_i32 = arith.constant 1 : i32
    %c32_i32 = arith.constant 32 : i32
    %cst_2 = arith.constant dense<0.000000e+00> : tensor<32x32xf32, #mma>
    %0 = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked}>>
    %1 = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked}>>
    %2 = tt.expand_dims %1 {axis = 1 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked}>> -> tensor<32x1xi32, #blocked>
    %3 = arith.muli %2, %cst : tensor<32x1xi32, #blocked>
    %4 = tt.splat %arg0 : !tt.ptr<f16> -> tensor<32x1x!tt.ptr<f16>, #blocked>
    %5 = tt.addptr %4, %3 : tensor<32x1x!tt.ptr<f16>, #blocked>, tensor<32x1xi32, #blocked>
    %6 = tt.broadcast %5 : tensor<32x1x!tt.ptr<f16>, #blocked> -> tensor<32x32x!tt.ptr<f16>, #blocked>
    %7 = tt.splat %arg1 : !tt.ptr<f16> -> tensor<32x1x!tt.ptr<f16>, #blocked>
    %8 = tt.expand_dims %0 {axis = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked}>> -> tensor<1x32xi32, #blocked>
    %9 = tt.broadcast %8 : tensor<1x32xi32, #blocked> -> tensor<32x32xi32, #blocked>
    %10 = ttg.local_alloc : () -> !ttg.memdesc<1x32x32xf16, #shared, #smem, mutable>
    %11 = ttg.local_alloc : () -> !ttg.memdesc<1x32x32xf16, #shared, #smem, mutable>
    %12 = arith.cmpi sgt, %arg4, %c0_i32 : i32
    %13 = tt.load %arg2, %12 : !tt.ptr<i32>
    %14 = arith.muli %13, %c32_i32 : i32
    %15 = tt.splat %14 : i32 -> tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked}>>
    %16 = tt.splat %14 : i32 -> tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked}>>
    %17 = arith.addi %15, %0 : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked}>>
    %18 = arith.addi %16, %1 : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked}>>
    %19 = tt.expand_dims %17 {axis = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked}>> -> tensor<1x32xi32, #blocked>
    %20 = tt.broadcast %19 : tensor<1x32xi32, #blocked> -> tensor<32x32xi32, #blocked>
    %21 = tt.addptr %6, %20 : tensor<32x32x!tt.ptr<f16>, #blocked>, tensor<32x32xi32, #blocked>
    %22 = ttg.memdesc_index %10[%c0_i32] : !ttg.memdesc<1x32x32xf16, #shared, #smem, mutable> -> !ttg.memdesc<32x32xf16, #shared, #smem, mutable>
    %23 = tt.splat %12 : i1 -> tensor<32x32xi1, #blocked>
    %24 = ttg.async_copy_global_to_local %21, %22 mask %23 {contiguity = 8 : i32} : tensor<32x32x!tt.ptr<f16>, #blocked> -> <32x32xf16, #shared, #smem, mutable>
    %25 = ttg.async_commit_group tokens %24
    %26 = tt.expand_dims %18 {axis = 1 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked}>> -> tensor<32x1xi32, #blocked>
    %27 = arith.muli %26, %cst_1 : tensor<32x1xi32, #blocked>
    %28 = tt.addptr %7, %27 : tensor<32x1x!tt.ptr<f16>, #blocked>, tensor<32x1xi32, #blocked>
    %29 = tt.broadcast %28 : tensor<32x1x!tt.ptr<f16>, #blocked> -> tensor<32x32x!tt.ptr<f16>, #blocked>
    %30 = tt.addptr %29, %9 : tensor<32x32x!tt.ptr<f16>, #blocked>, tensor<32x32xi32, #blocked>
    %31 = ttg.memdesc_index %11[%c0_i32] : !ttg.memdesc<1x32x32xf16, #shared, #smem, mutable> -> !ttg.memdesc<32x32xf16, #shared, #smem, mutable>
    %32 = ttg.async_copy_global_to_local %30, %31 mask %23 {contiguity = 8 : i32} : tensor<32x32x!tt.ptr<f16>, #blocked> -> <32x32xf16, #shared, #smem, mutable>
    %33 = ttg.async_commit_group tokens %32
    %34:5 = scf.for %arg5 = %c0_i32 to %arg4 step %c1_i32 iter_args(%arg6 = %cst_2, %arg7 = %c0_i32, %arg8 = %c-1_i32, %arg9 = %25, %arg10 = %33) -> (tensor<32x32xf32, #mma>, i32, i32, !ttg.async.token, !ttg.async.token)  : i32 {
      %47 = arith.subi %arg4, %c1_i32 : i32
      %48 = arith.cmpi slt, %arg5, %47 : i32
      %49 = arith.addi %arg8, %c1_i32 : i32
      %50 = arith.cmpi sge, %49, %c1_i32 : i32
      %51 = arith.select %50, %c0_i32, %49 : i32
      %52 = ttg.async_wait %arg9, %arg10 {num = 0 : i32}
      %53 = ttg.memdesc_index %10[%51] : !ttg.memdesc<1x32x32xf16, #shared, #smem, mutable> -> !ttg.memdesc<32x32xf16, #shared, #smem, mutable>
      %54 = ttg.local_load %53 token %52 : !ttg.memdesc<32x32xf16, #shared, #smem, mutable> -> tensor<32x32xf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 2}>>
      %55 = ttg.memdesc_index %11[%51] : !ttg.memdesc<1x32x32xf16, #shared, #smem, mutable> -> !ttg.memdesc<32x32xf16, #shared, #smem, mutable>
      %56 = ttg.local_load %55 token %52 : !ttg.memdesc<32x32xf16, #shared, #smem, mutable> -> tensor<32x32xf16, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 2}>>
      %57 = tt.dot %54, %56, %arg6, inputPrecision = tf32 : tensor<32x32xf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 2}>> * tensor<32x32xf16, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 2}>> -> tensor<32x32xf32, #mma>
      %58 = arith.addi %arg7, %c1_i32 : i32
      %59 = arith.cmpi sge, %58, %c1_i32 : i32
      %60 = arith.select %59, %c0_i32, %58 : i32
      %61 = arith.addi %arg5, %c1_i32 : i32
      %62 = tt.addptr %arg2, %61 : !tt.ptr<i32>, i32
      %63 = tt.load %62, %48 : !tt.ptr<i32>
      %64 = arith.muli %63, %c32_i32 : i32
      %65 = tt.splat %64 : i32 -> tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked}>>
      %66 = tt.splat %64 : i32 -> tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked}>>
      %67 = arith.addi %65, %0 : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked}>>
      %68 = arith.addi %66, %1 : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked}>>
      %69 = tt.expand_dims %67 {axis = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked}>> -> tensor<1x32xi32, #blocked>
      %70 = tt.broadcast %69 : tensor<1x32xi32, #blocked> -> tensor<32x32xi32, #blocked>
      %71 = tt.addptr %6, %70 : tensor<32x32x!tt.ptr<f16>, #blocked>, tensor<32x32xi32, #blocked>
      %72 = ttg.memdesc_index %10[%60] : !ttg.memdesc<1x32x32xf16, #shared, #smem, mutable> -> !ttg.memdesc<32x32xf16, #shared, #smem, mutable>
      %73 = tt.splat %48 : i1 -> tensor<32x32xi1, #blocked>
      %74 = ttg.async_copy_global_to_local %71, %72 mask %73 {contiguity = 8 : i32} : tensor<32x32x!tt.ptr<f16>, #blocked> -> <32x32xf16, #shared, #smem, mutable>
      %75 = ttg.async_commit_group tokens %74
      %76 = tt.expand_dims %68 {axis = 1 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked}>> -> tensor<32x1xi32, #blocked>
      %77 = arith.muli %76, %cst_1 : tensor<32x1xi32, #blocked>
      %78 = tt.addptr %7, %77 : tensor<32x1x!tt.ptr<f16>, #blocked>, tensor<32x1xi32, #blocked>
      %79 = tt.broadcast %78 : tensor<32x1x!tt.ptr<f16>, #blocked> -> tensor<32x32x!tt.ptr<f16>, #blocked>
      %80 = tt.addptr %79, %9 : tensor<32x32x!tt.ptr<f16>, #blocked>, tensor<32x32xi32, #blocked>
      %81 = ttg.memdesc_index %11[%60] : !ttg.memdesc<1x32x32xf16, #shared, #smem, mutable> -> !ttg.memdesc<32x32xf16, #shared, #smem, mutable>
      %82 = ttg.async_copy_global_to_local %80, %81 mask %73 {contiguity = 8 : i32} : tensor<32x32x!tt.ptr<f16>, #blocked> -> <32x32xf16, #shared, #smem, mutable>
      %83 = ttg.async_commit_group tokens %82
      scf.yield %57, %60, %51, %75, %83 : tensor<32x32xf32, #mma>, i32, i32, !ttg.async.token, !ttg.async.token
    }
    %35 = ttg.async_wait {num = 0 : i32}
    ttg.local_dealloc %11 : !ttg.memdesc<1x32x32xf16, #shared, #smem, mutable>
    ttg.local_dealloc %10 : !ttg.memdesc<1x32x32xf16, #shared, #smem, mutable>
    %36 = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked1}>>
    %37 = tt.expand_dims %36 {axis = 1 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked1}>> -> tensor<32x1xi32, #blocked1>
    %38 = arith.muli %37, %cst_0 : tensor<32x1xi32, #blocked1>
    %39 = tt.splat %arg3 : !tt.ptr<f32> -> tensor<32x1x!tt.ptr<f32>, #blocked1>
    %40 = tt.addptr %39, %38 : tensor<32x1x!tt.ptr<f32>, #blocked1>, tensor<32x1xi32, #blocked1>
    %41 = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked1}>>
    %42 = tt.expand_dims %41 {axis = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked1}>> -> tensor<1x32xi32, #blocked1>
    %43 = tt.broadcast %40 : tensor<32x1x!tt.ptr<f32>, #blocked1> -> tensor<32x32x!tt.ptr<f32>, #blocked1>
    %44 = tt.broadcast %42 : tensor<1x32xi32, #blocked1> -> tensor<32x32xi32, #blocked1>
    %45 = tt.addptr %43, %44 : tensor<32x32x!tt.ptr<f32>, #blocked1>, tensor<32x32xi32, #blocked1>
    %46 = ttg.convert_layout %34#0 : tensor<32x32xf32, #mma> -> tensor<32x32xf32, #blocked1>
    tt.store %45, %46 : tensor<32x32x!tt.ptr<f32>, #blocked1>
    tt.return
  }
}

