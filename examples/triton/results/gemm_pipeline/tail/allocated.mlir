#blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 32], warpsPerCTA = [4, 1], order = [1, 0]}>
#blocked1 = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 32], warpsPerCTA = [2, 2], order = [1, 0]}>
#mma = #ttg.nvidia_mma<{versionMajor = 2, versionMinor = 0, warpsPerCTA = [1, 4], instrShape = [16, 8]}>
#shared = #ttg.swizzled_shared<{vec = 8, perPhase = 2, maxPhase = 4, order = [1, 0]}>
#shared1 = #ttg.swizzled_shared<{vec = 8, perPhase = 1, maxPhase = 8, order = [1, 0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.shared = 8192 : i32, ttg.target = "cuda:89", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @matmul(%arg0: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %arg1: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %arg2: !tt.ptr<f32> {tt.divisibility = 16 : i32}, %arg3: !tt.ptr<f32> {tt.divisibility = 16 : i32}) attributes {noinline = false} {
    %cst = arith.constant dense<0.000000e+00> : tensor<32x64xf32, #mma>
    %cst_0 = arith.constant dense<33> : tensor<1x32xi32, #blocked>
    %c32_i32 = arith.constant 32 : i32
    %c64_i32 = arith.constant 64 : i32
    %cst_1 = arith.constant dense<0.000000e+00> : tensor<32x64xf16, #blocked1>
    %cst_2 = arith.constant dense<0.000000e+00> : tensor<32x32xf16, #blocked>
    %c33_i32 = arith.constant 33 : i32
    %c0_i32 = arith.constant 0 : i32
    %cst_3 = arith.constant dense<65> : tensor<1x64xi32, #blocked1>
    %cst_4 = arith.constant dense<65> : tensor<32x1xi32, #blocked1>
    %cst_5 = arith.constant dense<33> : tensor<32x1xi32, #blocked>
    %cst_6 = arith.constant dense<33> : tensor<32x1xi32, #blocked1>
    %0 = tt.get_program_id x : i32
    %1 = arith.muli %0, %c32_i32 : i32
    %2 = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked}>>
    %3 = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked1}>>
    %4 = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked}>>
    %5 = tt.splat %1 : i32 -> tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked}>>
    %6 = tt.splat %1 : i32 -> tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked1}>>
    %7 = arith.addi %5, %2 : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked}>>
    %8 = arith.addi %6, %3 : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked1}>>
    %9 = tt.get_program_id y : i32
    %10 = arith.muli %9, %c64_i32 : i32
    %11 = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 0, parent = #blocked1}>>
    %12 = tt.splat %10 : i32 -> tensor<64xi32, #ttg.slice<{dim = 0, parent = #blocked1}>>
    %13 = arith.addi %12, %11 : tensor<64xi32, #ttg.slice<{dim = 0, parent = #blocked1}>>
    %14 = tt.expand_dims %7 {axis = 1 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked}>> -> tensor<32x1xi32, #blocked>
    %15 = arith.muli %14, %cst_5 : tensor<32x1xi32, #blocked>
    %16 = tt.splat %arg0 : !tt.ptr<f16> -> tensor<32x1x!tt.ptr<f16>, #blocked>
    %17 = tt.addptr %16, %15 : tensor<32x1x!tt.ptr<f16>, #blocked>, tensor<32x1xi32, #blocked>
    %18 = tt.broadcast %17 : tensor<32x1x!tt.ptr<f16>, #blocked> -> tensor<32x32x!tt.ptr<f16>, #blocked>
    %19 = arith.cmpi slt, %14, %cst_5 : tensor<32x1xi32, #blocked>
    %20 = tt.broadcast %19 : tensor<32x1xi1, #blocked> -> tensor<32x32xi1, #blocked>
    %21 = tt.splat %arg1 : !tt.ptr<f16> -> tensor<32x1x!tt.ptr<f16>, #blocked1>
    %22 = tt.expand_dims %13 {axis = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 0, parent = #blocked1}>> -> tensor<1x64xi32, #blocked1>
    %23 = tt.broadcast %22 : tensor<1x64xi32, #blocked1> -> tensor<32x64xi32, #blocked1>
    %24 = arith.cmpi slt, %22, %cst_3 : tensor<1x64xi32, #blocked1>
    %25 = tt.broadcast %24 : tensor<1x64xi1, #blocked1> -> tensor<32x64xi1, #blocked1>
    %26 = scf.for %arg4 = %c0_i32 to %c33_i32 step %c32_i32 iter_args(%arg5 = %cst) -> (tensor<32x64xf32, #mma>)  : i32 {
      %37 = tt.splat %arg4 : i32 -> tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked1}>>
      %38 = tt.splat %arg4 : i32 -> tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked}>>
      %39 = arith.addi %37, %3 : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked1}>>
      %40 = arith.addi %38, %4 : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked}>>
      %41 = tt.expand_dims %40 {axis = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked}>> -> tensor<1x32xi32, #blocked>
      %42 = tt.broadcast %41 : tensor<1x32xi32, #blocked> -> tensor<32x32xi32, #blocked>
      %43 = tt.addptr %18, %42 : tensor<32x32x!tt.ptr<f16>, #blocked>, tensor<32x32xi32, #blocked>
      %44 = arith.cmpi slt, %41, %cst_0 : tensor<1x32xi32, #blocked>
      %45 = tt.broadcast %44 : tensor<1x32xi1, #blocked> -> tensor<32x32xi1, #blocked>
      %46 = arith.andi %20, %45 : tensor<32x32xi1, #blocked>
      %47 = tt.load %43, %46, %cst_2 : tensor<32x32x!tt.ptr<f16>, #blocked>
      %48 = ttg.local_alloc %47 {allocation.offset = 4096 : i32} : (tensor<32x32xf16, #blocked>) -> !ttg.memdesc<32x32xf16, #shared, #smem>
      %49 = tt.expand_dims %39 {axis = 1 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked1}>> -> tensor<32x1xi32, #blocked1>
      %50 = arith.muli %49, %cst_4 : tensor<32x1xi32, #blocked1>
      %51 = tt.addptr %21, %50 : tensor<32x1x!tt.ptr<f16>, #blocked1>, tensor<32x1xi32, #blocked1>
      %52 = tt.broadcast %51 : tensor<32x1x!tt.ptr<f16>, #blocked1> -> tensor<32x64x!tt.ptr<f16>, #blocked1>
      %53 = tt.addptr %52, %23 : tensor<32x64x!tt.ptr<f16>, #blocked1>, tensor<32x64xi32, #blocked1>
      %54 = arith.cmpi slt, %49, %cst_6 : tensor<32x1xi32, #blocked1>
      %55 = tt.broadcast %54 : tensor<32x1xi1, #blocked1> -> tensor<32x64xi1, #blocked1>
      %56 = arith.andi %55, %25 : tensor<32x64xi1, #blocked1>
      %57 = tt.load %53, %56, %cst_1 : tensor<32x64x!tt.ptr<f16>, #blocked1>
      %58 = ttg.local_alloc %57 {allocation.offset = 0 : i32} : (tensor<32x64xf16, #blocked1>) -> !ttg.memdesc<32x64xf16, #shared1, #smem>
      %59 = ttg.local_load %48 : !ttg.memdesc<32x32xf16, #shared, #smem> -> tensor<32x32xf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 2}>>
      %60 = ttg.local_load %58 : !ttg.memdesc<32x64xf16, #shared1, #smem> -> tensor<32x64xf16, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 2}>>
      %61 = tt.dot %59, %60, %arg5, inputPrecision = tf32 : tensor<32x32xf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 2}>> * tensor<32x64xf16, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 2}>> -> tensor<32x64xf32, #mma>
      scf.yield %61 : tensor<32x64xf32, #mma>
    }
    %27 = tt.expand_dims %8 {axis = 1 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked1}>> -> tensor<32x1xi32, #blocked1>
    %28 = arith.muli %27, %cst_4 : tensor<32x1xi32, #blocked1>
    %29 = tt.splat %arg3 : !tt.ptr<f32> -> tensor<32x1x!tt.ptr<f32>, #blocked1>
    %30 = tt.addptr %29, %28 : tensor<32x1x!tt.ptr<f32>, #blocked1>, tensor<32x1xi32, #blocked1>
    %31 = tt.broadcast %30 : tensor<32x1x!tt.ptr<f32>, #blocked1> -> tensor<32x64x!tt.ptr<f32>, #blocked1>
    %32 = tt.addptr %31, %23 : tensor<32x64x!tt.ptr<f32>, #blocked1>, tensor<32x64xi32, #blocked1>
    %33 = arith.cmpi slt, %27, %cst_6 : tensor<32x1xi32, #blocked1>
    %34 = tt.broadcast %33 : tensor<32x1xi1, #blocked1> -> tensor<32x64xi1, #blocked1>
    %35 = arith.andi %34, %25 : tensor<32x64xi1, #blocked1>
    %36 = ttg.convert_layout %26 {allocation.offset = 0 : i32} : tensor<32x64xf32, #mma> -> tensor<32x64xf32, #blocked1>
    tt.store %32, %36, %35 : tensor<32x64x!tt.ptr<f32>, #blocked1>
    tt.return
  }
}

