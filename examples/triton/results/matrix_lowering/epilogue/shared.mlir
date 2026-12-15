#blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 32], warpsPerCTA = [4, 1], order = [1, 0]}>
#mma = #ttg.nvidia_mma<{versionMajor = 2, versionMinor = 0, warpsPerCTA = [2, 2], instrShape = [16, 8]}>
#shared = #ttg.swizzled_shared<{vec = 8, perPhase = 2, maxPhase = 4, order = [1, 0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:89", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @matmul(%arg0: !tt.ptr<f16>, %arg1: !tt.ptr<f16>, %arg2: !tt.ptr<f32>, %arg3: !tt.ptr<f32>, %arg4: i32, %arg5: i32, %arg6: i32) attributes {noinline = false} {
    %cst = arith.constant dense<2.000000e+00> : tensor<32x32xf32, #mma>
    %cst_0 = arith.constant dense<0.000000e+00> : tensor<32x32xf32, #mma>
    %cst_1 = arith.constant dense<0.000000e+00> : tensor<32x32xf16, #blocked>
    %cst_2 = arith.constant dense<32> : tensor<32x1xi32, #blocked>
    %cst_3 = arith.constant dense<0.000000e+00> : tensor<32xf32, #ttg.slice<{dim = 0, parent = #mma}>>
    %0 = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #mma}>>
    %1 = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked}>>
    %2 = tt.expand_dims %1 {axis = 1 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked}>> -> tensor<32x1xi32, #blocked>
    %3 = arith.muli %2, %cst_2 : tensor<32x1xi32, #blocked>
    %4 = tt.splat %arg0 : !tt.ptr<f16> -> tensor<32x1x!tt.ptr<f16>, #blocked>
    %5 = tt.addptr %4, %3 : tensor<32x1x!tt.ptr<f16>, #blocked>, tensor<32x1xi32, #blocked>
    %6 = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked}>>
    %7 = tt.expand_dims %6 {axis = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked}>> -> tensor<1x32xi32, #blocked>
    %8 = tt.broadcast %5 : tensor<32x1x!tt.ptr<f16>, #blocked> -> tensor<32x32x!tt.ptr<f16>, #blocked>
    %9 = tt.broadcast %7 : tensor<1x32xi32, #blocked> -> tensor<32x32xi32, #blocked>
    %10 = tt.addptr %8, %9 : tensor<32x32x!tt.ptr<f16>, #blocked>, tensor<32x32xi32, #blocked>
    %11 = tt.splat %arg4 : i32 -> tensor<32x1xi32, #blocked>
    %12 = arith.cmpi slt, %2, %11 : tensor<32x1xi32, #blocked>
    %13 = tt.splat %arg6 : i32 -> tensor<1x32xi32, #blocked>
    %14 = arith.cmpi slt, %7, %13 : tensor<1x32xi32, #blocked>
    %15 = tt.broadcast %12 : tensor<32x1xi1, #blocked> -> tensor<32x32xi1, #blocked>
    %16 = tt.broadcast %14 : tensor<1x32xi1, #blocked> -> tensor<32x32xi1, #blocked>
    %17 = arith.andi %15, %16 : tensor<32x32xi1, #blocked>
    %18 = tt.load %10, %17, %cst_1 : tensor<32x32x!tt.ptr<f16>, #blocked>
    %19 = tt.splat %arg1 : !tt.ptr<f16> -> tensor<32x1x!tt.ptr<f16>, #blocked>
    %20 = tt.addptr %19, %3 : tensor<32x1x!tt.ptr<f16>, #blocked>, tensor<32x1xi32, #blocked>
    %21 = tt.broadcast %20 : tensor<32x1x!tt.ptr<f16>, #blocked> -> tensor<32x32x!tt.ptr<f16>, #blocked>
    %22 = tt.addptr %21, %9 : tensor<32x32x!tt.ptr<f16>, #blocked>, tensor<32x32xi32, #blocked>
    %23 = tt.splat %arg6 : i32 -> tensor<32x1xi32, #blocked>
    %24 = arith.cmpi slt, %2, %23 : tensor<32x1xi32, #blocked>
    %25 = tt.splat %arg5 : i32 -> tensor<1x32xi32, #blocked>
    %26 = arith.cmpi slt, %7, %25 : tensor<1x32xi32, #blocked>
    %27 = tt.broadcast %24 : tensor<32x1xi1, #blocked> -> tensor<32x32xi1, #blocked>
    %28 = tt.broadcast %26 : tensor<1x32xi1, #blocked> -> tensor<32x32xi1, #blocked>
    %29 = arith.andi %27, %28 : tensor<32x32xi1, #blocked>
    %30 = tt.load %22, %29, %cst_1 : tensor<32x32x!tt.ptr<f16>, #blocked>
    %31 = ttg.local_alloc %18 : (tensor<32x32xf16, #blocked>) -> !ttg.memdesc<32x32xf16, #shared, #smem>
    %32 = ttg.local_load %31 : !ttg.memdesc<32x32xf16, #shared, #smem> -> tensor<32x32xf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 2}>>
    %33 = ttg.local_alloc %30 : (tensor<32x32xf16, #blocked>) -> !ttg.memdesc<32x32xf16, #shared, #smem>
    %34 = ttg.local_load %33 : !ttg.memdesc<32x32xf16, #shared, #smem> -> tensor<32x32xf16, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 2}>>
    %35 = tt.dot %32, %34, %cst_0 : tensor<32x32xf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 2}>> * tensor<32x32xf16, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 2}>> -> tensor<32x32xf32, #mma>
    %36 = tt.splat %arg2 : !tt.ptr<f32> -> tensor<32x!tt.ptr<f32>, #ttg.slice<{dim = 0, parent = #mma}>>
    %37 = tt.addptr %36, %0 : tensor<32x!tt.ptr<f32>, #ttg.slice<{dim = 0, parent = #mma}>>, tensor<32xi32, #ttg.slice<{dim = 0, parent = #mma}>>
    %38 = tt.splat %arg5 : i32 -> tensor<32xi32, #ttg.slice<{dim = 0, parent = #mma}>>
    %39 = arith.cmpi slt, %0, %38 : tensor<32xi32, #ttg.slice<{dim = 0, parent = #mma}>>
    %40 = tt.load %37, %39, %cst_3 : tensor<32x!tt.ptr<f32>, #ttg.slice<{dim = 0, parent = #mma}>>
    %41 = arith.mulf %35, %cst : tensor<32x32xf32, #mma>
    %42 = tt.expand_dims %40 {axis = 0 : i32} : tensor<32xf32, #ttg.slice<{dim = 0, parent = #mma}>> -> tensor<1x32xf32, #mma>
    %43 = tt.broadcast %42 : tensor<1x32xf32, #mma> -> tensor<32x32xf32, #mma>
    %44 = arith.addf %41, %43 : tensor<32x32xf32, #mma>
    %45 = arith.maxnumf %44, %cst_0 : tensor<32x32xf32, #mma>
    %46 = tt.splat %arg3 : !tt.ptr<f32> -> tensor<32x1x!tt.ptr<f32>, #blocked>
    %47 = tt.addptr %46, %3 : tensor<32x1x!tt.ptr<f32>, #blocked>, tensor<32x1xi32, #blocked>
    %48 = tt.broadcast %47 : tensor<32x1x!tt.ptr<f32>, #blocked> -> tensor<32x32x!tt.ptr<f32>, #blocked>
    %49 = tt.addptr %48, %9 : tensor<32x32x!tt.ptr<f32>, #blocked>, tensor<32x32xi32, #blocked>
    %50 = arith.andi %15, %28 : tensor<32x32xi1, #blocked>
    %51 = ttg.convert_layout %45 : tensor<32x32xf32, #mma> -> tensor<32x32xf32, #blocked>
    tt.store %49, %51, %50 : tensor<32x32x!tt.ptr<f32>, #blocked>
    tt.return
  }
}

