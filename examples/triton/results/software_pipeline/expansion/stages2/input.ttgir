#blocked = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [8, 4], warpsPerCTA = [4, 1], order = [1, 0]}>
#blocked1 = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [4, 8], warpsPerCTA = [4, 1], order = [1, 0]}>
#mma = #ttg.nvidia_mma<{versionMajor = 2, versionMinor = 0, warpsPerCTA = [2, 2], instrShape = [16, 8]}>
#shared = #ttg.swizzled_shared<{vec = 8, perPhase = 2, maxPhase = 4, order = [1, 0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:89", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @tiles(%arg0: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %arg1: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %arg2: !tt.ptr<f32> {tt.divisibility = 16 : i32}, %arg3: i32) attributes {noinline = false} {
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
    %12 = arith.cmpi sgt, %arg3, %c0_i32 : i32
    %13 = tt.addptr %6, %9 : tensor<32x32x!tt.ptr<f16>, #blocked>, tensor<32x32xi32, #blocked>
    %14 = ttg.memdesc_index %10[%c0_i32] : !ttg.memdesc<1x32x32xf16, #shared, #smem, mutable> -> !ttg.memdesc<32x32xf16, #shared, #smem, mutable>
    %15 = tt.splat %12 : i1 -> tensor<32x32xi1, #blocked>
    %16 = ttg.async_copy_global_to_local %13, %14 mask %15 {contiguity = 8 : i32} : tensor<32x32x!tt.ptr<f16>, #blocked> -> <32x32xf16, #shared, #smem, mutable>
    %17 = ttg.async_commit_group tokens %16
    %18 = arith.muli %2, %cst_1 : tensor<32x1xi32, #blocked>
    %19 = tt.addptr %7, %18 : tensor<32x1x!tt.ptr<f16>, #blocked>, tensor<32x1xi32, #blocked>
    %20 = tt.broadcast %19 : tensor<32x1x!tt.ptr<f16>, #blocked> -> tensor<32x32x!tt.ptr<f16>, #blocked>
    %21 = tt.addptr %20, %9 : tensor<32x32x!tt.ptr<f16>, #blocked>, tensor<32x32xi32, #blocked>
    %22 = ttg.memdesc_index %11[%c0_i32] : !ttg.memdesc<1x32x32xf16, #shared, #smem, mutable> -> !ttg.memdesc<32x32xf16, #shared, #smem, mutable>
    %23 = ttg.async_copy_global_to_local %21, %22 mask %15 {contiguity = 8 : i32} : tensor<32x32x!tt.ptr<f16>, #blocked> -> <32x32xf16, #shared, #smem, mutable>
    %24 = ttg.async_commit_group tokens %23
    %25:5 = scf.for %arg4 = %c0_i32 to %arg3 step %c1_i32 iter_args(%arg5 = %cst_2, %arg6 = %c0_i32, %arg7 = %c-1_i32, %arg8 = %17, %arg9 = %24) -> (tensor<32x32xf32, #mma>, i32, i32, !ttg.async.token, !ttg.async.token)  : i32 {
      %38 = arith.subi %arg3, %c1_i32 : i32
      %39 = arith.cmpi slt, %arg4, %38 : i32
      %40 = arith.addi %arg7, %c1_i32 : i32
      %41 = arith.cmpi sge, %40, %c1_i32 : i32
      %42 = arith.select %41, %c0_i32, %40 : i32
      %43 = ttg.async_wait %arg8, %arg9 {num = 0 : i32}
      %44 = ttg.memdesc_index %10[%42] : !ttg.memdesc<1x32x32xf16, #shared, #smem, mutable> -> !ttg.memdesc<32x32xf16, #shared, #smem, mutable>
      %45 = ttg.local_load %44 token %43 : !ttg.memdesc<32x32xf16, #shared, #smem, mutable> -> tensor<32x32xf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 2}>>
      %46 = ttg.memdesc_index %11[%42] : !ttg.memdesc<1x32x32xf16, #shared, #smem, mutable> -> !ttg.memdesc<32x32xf16, #shared, #smem, mutable>
      %47 = ttg.local_load %46 token %43 : !ttg.memdesc<32x32xf16, #shared, #smem, mutable> -> tensor<32x32xf16, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 2}>>
      %48 = tt.dot %45, %47, %arg5, inputPrecision = tf32 : tensor<32x32xf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 2}>> * tensor<32x32xf16, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 2}>> -> tensor<32x32xf32, #mma>
      %49 = arith.addi %arg6, %c1_i32 : i32
      %50 = arith.cmpi sge, %49, %c1_i32 : i32
      %51 = arith.select %50, %c0_i32, %49 : i32
      %52 = arith.addi %arg4, %c1_i32 : i32
      %53 = arith.muli %52, %c32_i32 : i32
      %54 = tt.splat %53 : i32 -> tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked}>>
      %55 = tt.splat %53 : i32 -> tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked}>>
      %56 = arith.addi %54, %0 : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked}>>
      %57 = arith.addi %55, %1 : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked}>>
      %58 = tt.expand_dims %56 {axis = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked}>> -> tensor<1x32xi32, #blocked>
      %59 = tt.broadcast %58 : tensor<1x32xi32, #blocked> -> tensor<32x32xi32, #blocked>
      %60 = tt.addptr %6, %59 : tensor<32x32x!tt.ptr<f16>, #blocked>, tensor<32x32xi32, #blocked>
      %61 = ttg.memdesc_index %10[%51] : !ttg.memdesc<1x32x32xf16, #shared, #smem, mutable> -> !ttg.memdesc<32x32xf16, #shared, #smem, mutable>
      %62 = tt.splat %39 : i1 -> tensor<32x32xi1, #blocked>
      %63 = ttg.async_copy_global_to_local %60, %61 mask %62 {contiguity = 8 : i32} : tensor<32x32x!tt.ptr<f16>, #blocked> -> <32x32xf16, #shared, #smem, mutable>
      %64 = ttg.async_commit_group tokens %63
      %65 = tt.expand_dims %57 {axis = 1 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked}>> -> tensor<32x1xi32, #blocked>
      %66 = arith.muli %65, %cst_1 : tensor<32x1xi32, #blocked>
      %67 = tt.addptr %7, %66 : tensor<32x1x!tt.ptr<f16>, #blocked>, tensor<32x1xi32, #blocked>
      %68 = tt.broadcast %67 : tensor<32x1x!tt.ptr<f16>, #blocked> -> tensor<32x32x!tt.ptr<f16>, #blocked>
      %69 = tt.addptr %68, %9 : tensor<32x32x!tt.ptr<f16>, #blocked>, tensor<32x32xi32, #blocked>
      %70 = ttg.memdesc_index %11[%51] : !ttg.memdesc<1x32x32xf16, #shared, #smem, mutable> -> !ttg.memdesc<32x32xf16, #shared, #smem, mutable>
      %71 = ttg.async_copy_global_to_local %69, %70 mask %62 {contiguity = 8 : i32} : tensor<32x32x!tt.ptr<f16>, #blocked> -> <32x32xf16, #shared, #smem, mutable>
      %72 = ttg.async_commit_group tokens %71
      scf.yield %48, %51, %42, %64, %72 : tensor<32x32xf32, #mma>, i32, i32, !ttg.async.token, !ttg.async.token
    }
    %26 = ttg.async_wait {num = 0 : i32}
    ttg.local_dealloc %11 : !ttg.memdesc<1x32x32xf16, #shared, #smem, mutable>
    ttg.local_dealloc %10 : !ttg.memdesc<1x32x32xf16, #shared, #smem, mutable>
    %27 = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked1}>>
    %28 = tt.expand_dims %27 {axis = 1 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked1}>> -> tensor<32x1xi32, #blocked1>
    %29 = arith.muli %28, %cst_0 : tensor<32x1xi32, #blocked1>
    %30 = tt.splat %arg2 : !tt.ptr<f32> -> tensor<32x1x!tt.ptr<f32>, #blocked1>
    %31 = tt.addptr %30, %29 : tensor<32x1x!tt.ptr<f32>, #blocked1>, tensor<32x1xi32, #blocked1>
    %32 = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked1}>>
    %33 = tt.expand_dims %32 {axis = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked1}>> -> tensor<1x32xi32, #blocked1>
    %34 = tt.broadcast %31 : tensor<32x1x!tt.ptr<f32>, #blocked1> -> tensor<32x32x!tt.ptr<f32>, #blocked1>
    %35 = tt.broadcast %33 : tensor<1x32xi32, #blocked1> -> tensor<32x32xi32, #blocked1>
    %36 = tt.addptr %34, %35 : tensor<32x32x!tt.ptr<f32>, #blocked1>, tensor<32x32xi32, #blocked1>
    %37 = ttg.convert_layout %25#0 : tensor<32x32xf32, #mma> -> tensor<32x32xf32, #blocked1>
    tt.store %36, %37 : tensor<32x32x!tt.ptr<f32>, #blocked1>
    tt.return
  }
}

