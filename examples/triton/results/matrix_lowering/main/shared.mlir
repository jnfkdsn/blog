#blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 32], warpsPerCTA = [4, 1], order = [1, 0]}>
#mma = #ttg.nvidia_mma<{versionMajor = 2, versionMinor = 0, warpsPerCTA = [2, 2], instrShape = [16, 8]}>
#shared = #ttg.swizzled_shared<{vec = 8, perPhase = 2, maxPhase = 4, order = [1, 0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:89", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @matmul(%arg0: !tt.ptr<f16>, %arg1: !tt.ptr<f16>, %arg2: !tt.ptr<f32>, %arg3: !tt.ptr<f32>, %arg4: i32, %arg5: i32, %arg6: i32) attributes {noinline = false} {
    %cst = arith.constant dense<0.000000e+00> : tensor<32x32xf32, #mma>
    %cst_0 = arith.constant dense<0.000000e+00> : tensor<32x32xf16, #blocked>
    %cst_1 = arith.constant dense<32> : tensor<32x1xi32, #blocked>
    %0 = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked}>>
    %1 = tt.expand_dims %0 {axis = 1 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked}>> -> tensor<32x1xi32, #blocked>
    %2 = arith.muli %1, %cst_1 : tensor<32x1xi32, #blocked>
    %3 = tt.splat %arg0 : !tt.ptr<f16> -> tensor<32x1x!tt.ptr<f16>, #blocked>
    %4 = tt.addptr %3, %2 : tensor<32x1x!tt.ptr<f16>, #blocked>, tensor<32x1xi32, #blocked>
    %5 = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked}>>
    %6 = tt.expand_dims %5 {axis = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked}>> -> tensor<1x32xi32, #blocked>
    %7 = tt.broadcast %4 : tensor<32x1x!tt.ptr<f16>, #blocked> -> tensor<32x32x!tt.ptr<f16>, #blocked>
    %8 = tt.broadcast %6 : tensor<1x32xi32, #blocked> -> tensor<32x32xi32, #blocked>
    %9 = tt.addptr %7, %8 : tensor<32x32x!tt.ptr<f16>, #blocked>, tensor<32x32xi32, #blocked>
    %10 = tt.splat %arg4 : i32 -> tensor<32x1xi32, #blocked>
    %11 = arith.cmpi slt, %1, %10 : tensor<32x1xi32, #blocked>
    %12 = tt.splat %arg6 : i32 -> tensor<1x32xi32, #blocked>
    %13 = arith.cmpi slt, %6, %12 : tensor<1x32xi32, #blocked>
    %14 = tt.broadcast %11 : tensor<32x1xi1, #blocked> -> tensor<32x32xi1, #blocked>
    %15 = tt.broadcast %13 : tensor<1x32xi1, #blocked> -> tensor<32x32xi1, #blocked>
    %16 = arith.andi %14, %15 : tensor<32x32xi1, #blocked>
    %17 = tt.load %9, %16, %cst_0 : tensor<32x32x!tt.ptr<f16>, #blocked>
    %18 = tt.splat %arg1 : !tt.ptr<f16> -> tensor<32x1x!tt.ptr<f16>, #blocked>
    %19 = tt.addptr %18, %2 : tensor<32x1x!tt.ptr<f16>, #blocked>, tensor<32x1xi32, #blocked>
    %20 = tt.broadcast %19 : tensor<32x1x!tt.ptr<f16>, #blocked> -> tensor<32x32x!tt.ptr<f16>, #blocked>
    %21 = tt.addptr %20, %8 : tensor<32x32x!tt.ptr<f16>, #blocked>, tensor<32x32xi32, #blocked>
    %22 = tt.splat %arg6 : i32 -> tensor<32x1xi32, #blocked>
    %23 = arith.cmpi slt, %1, %22 : tensor<32x1xi32, #blocked>
    %24 = tt.splat %arg5 : i32 -> tensor<1x32xi32, #blocked>
    %25 = arith.cmpi slt, %6, %24 : tensor<1x32xi32, #blocked>
    %26 = tt.broadcast %23 : tensor<32x1xi1, #blocked> -> tensor<32x32xi1, #blocked>
    %27 = tt.broadcast %25 : tensor<1x32xi1, #blocked> -> tensor<32x32xi1, #blocked>
    %28 = arith.andi %26, %27 : tensor<32x32xi1, #blocked>
    %29 = tt.load %21, %28, %cst_0 : tensor<32x32x!tt.ptr<f16>, #blocked>
    %30 = ttg.local_alloc %17 : (tensor<32x32xf16, #blocked>) -> !ttg.memdesc<32x32xf16, #shared, #smem>
    %31 = ttg.local_load %30 : !ttg.memdesc<32x32xf16, #shared, #smem> -> tensor<32x32xf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 2}>>
    %32 = ttg.local_alloc %29 : (tensor<32x32xf16, #blocked>) -> !ttg.memdesc<32x32xf16, #shared, #smem>
    %33 = ttg.local_load %32 : !ttg.memdesc<32x32xf16, #shared, #smem> -> tensor<32x32xf16, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 2}>>
    %34 = tt.dot %31, %33, %cst : tensor<32x32xf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 2}>> * tensor<32x32xf16, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 2}>> -> tensor<32x32xf32, #mma>
    %35 = tt.splat %arg3 : !tt.ptr<f32> -> tensor<32x1x!tt.ptr<f32>, #blocked>
    %36 = tt.addptr %35, %2 : tensor<32x1x!tt.ptr<f32>, #blocked>, tensor<32x1xi32, #blocked>
    %37 = tt.broadcast %36 : tensor<32x1x!tt.ptr<f32>, #blocked> -> tensor<32x32x!tt.ptr<f32>, #blocked>
    %38 = tt.addptr %37, %8 : tensor<32x32x!tt.ptr<f32>, #blocked>, tensor<32x32xi32, #blocked>
    %39 = arith.andi %14, %27 : tensor<32x32xi1, #blocked>
    %40 = ttg.convert_layout %34 : tensor<32x32xf32, #mma> -> tensor<32x32xf32, #blocked>
    tt.store %38, %40, %39 : tensor<32x32x!tt.ptr<f32>, #blocked>
    tt.return
  }
}

