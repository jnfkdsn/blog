#blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [2, 16], warpsPerCTA = [4, 1], order = [1, 0]}>
#blocked1 = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 32], warpsPerCTA = [4, 1], order = [1, 0]}>
#mma = #ttg.nvidia_mma<{versionMajor = 2, versionMinor = 0, warpsPerCTA = [4, 1], instrShape = [16, 8]}>
#shared = #ttg.swizzled_shared<{vec = 8, perPhase = 1, maxPhase = 4, order = [1, 0]}>
#shared1 = #ttg.swizzled_shared<{vec = 8, perPhase = 2, maxPhase = 2, order = [1, 0]}>
#shared2 = #ttg.swizzled_shared<{vec = 8, perPhase = 2, maxPhase = 4, order = [1, 0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:89", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @dot(%arg0: !tt.ptr<f32>, %arg1: !tt.ptr<f32>, %arg2: !tt.ptr<f32>) attributes {noinline = false} {
    %cst = arith.constant dense<0.000000e+00> : tensor<16x16xf32, #mma>
    %cst_0 = arith.constant dense<16> : tensor<16x1xi32, #blocked>
    %cst_1 = arith.constant dense<16> : tensor<32x1xi32, #blocked>
    %cst_2 = arith.constant dense<32> : tensor<16x1xi32, #blocked1>
    %0 = tt.make_range {end = 16 : i32, start = 0 : i32} : tensor<16xi32, #ttg.slice<{dim = 1, parent = #blocked1}>>
    %1 = tt.make_range {end = 16 : i32, start = 0 : i32} : tensor<16xi32, #ttg.slice<{dim = 1, parent = #blocked}>>
    %2 = tt.expand_dims %0 {axis = 1 : i32} : tensor<16xi32, #ttg.slice<{dim = 1, parent = #blocked1}>> -> tensor<16x1xi32, #blocked1>
    %3 = tt.expand_dims %1 {axis = 1 : i32} : tensor<16xi32, #ttg.slice<{dim = 1, parent = #blocked}>> -> tensor<16x1xi32, #blocked>
    %4 = arith.muli %2, %cst_2 : tensor<16x1xi32, #blocked1>
    %5 = tt.splat %arg0 : !tt.ptr<f32> -> tensor<16x1x!tt.ptr<f32>, #blocked1>
    %6 = tt.addptr %5, %4 : tensor<16x1x!tt.ptr<f32>, #blocked1>, tensor<16x1xi32, #blocked1>
    %7 = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked1}>>
    %8 = tt.expand_dims %7 {axis = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked1}>> -> tensor<1x32xi32, #blocked1>
    %9 = tt.broadcast %6 : tensor<16x1x!tt.ptr<f32>, #blocked1> -> tensor<16x32x!tt.ptr<f32>, #blocked1>
    %10 = tt.broadcast %8 : tensor<1x32xi32, #blocked1> -> tensor<16x32xi32, #blocked1>
    %11 = tt.addptr %9, %10 : tensor<16x32x!tt.ptr<f32>, #blocked1>, tensor<16x32xi32, #blocked1>
    %12 = tt.load %11 : tensor<16x32x!tt.ptr<f32>, #blocked1>
    %13 = ttg.local_alloc %12 : (tensor<16x32xf32, #blocked1>) -> !ttg.memdesc<16x32xf32, #shared, #smem>
    %14 = ttg.local_load %13 : !ttg.memdesc<16x32xf32, #shared, #smem> -> tensor<16x32xf32, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 2}>>
    %15 = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked}>>
    %16 = tt.expand_dims %15 {axis = 1 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked}>> -> tensor<32x1xi32, #blocked>
    %17 = arith.muli %16, %cst_1 : tensor<32x1xi32, #blocked>
    %18 = tt.splat %arg1 : !tt.ptr<f32> -> tensor<32x1x!tt.ptr<f32>, #blocked>
    %19 = tt.addptr %18, %17 : tensor<32x1x!tt.ptr<f32>, #blocked>, tensor<32x1xi32, #blocked>
    %20 = tt.make_range {end = 16 : i32, start = 0 : i32} : tensor<16xi32, #ttg.slice<{dim = 0, parent = #blocked}>>
    %21 = tt.expand_dims %20 {axis = 0 : i32} : tensor<16xi32, #ttg.slice<{dim = 0, parent = #blocked}>> -> tensor<1x16xi32, #blocked>
    %22 = tt.broadcast %19 : tensor<32x1x!tt.ptr<f32>, #blocked> -> tensor<32x16x!tt.ptr<f32>, #blocked>
    %23 = tt.broadcast %21 : tensor<1x16xi32, #blocked> -> tensor<32x16xi32, #blocked>
    %24 = tt.addptr %22, %23 : tensor<32x16x!tt.ptr<f32>, #blocked>, tensor<32x16xi32, #blocked>
    %25 = tt.load %24 : tensor<32x16x!tt.ptr<f32>, #blocked>
    %26 = ttg.local_alloc %25 : (tensor<32x16xf32, #blocked>) -> !ttg.memdesc<32x16xf32, #shared1, #smem>
    %27 = ttg.local_load %26 : !ttg.memdesc<32x16xf32, #shared1, #smem> -> tensor<32x16xf32, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 2}>>
    %28 = arith.truncf %14 : tensor<16x32xf32, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 2}>> to tensor<16x32xbf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 2}>>
    %29 = arith.truncf %12 : tensor<16x32xf32, #blocked1> to tensor<16x32xbf16, #blocked1>
    %30 = ttg.local_alloc %29 : (tensor<16x32xbf16, #blocked1>) -> !ttg.memdesc<16x32xbf16, #shared2, #smem>
    %31 = arith.extf %28 : tensor<16x32xbf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 2}>> to tensor<16x32xf32, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 2}>>
    %32 = arith.subf %14, %31 : tensor<16x32xf32, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 2}>>
    %33 = arith.truncf %32 : tensor<16x32xf32, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 2}>> to tensor<16x32xbf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 2}>>
    %34 = arith.truncf %27 : tensor<32x16xf32, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 2}>> to tensor<32x16xbf16, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 2}>>
    %35 = arith.extf %34 : tensor<32x16xbf16, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 2}>> to tensor<32x16xf32, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 2}>>
    %36 = arith.subf %27, %35 : tensor<32x16xf32, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 2}>>
    %37 = arith.truncf %36 : tensor<32x16xf32, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 2}>> to tensor<32x16xbf16, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 2}>>
    %38 = tt.dot %33, %34, %cst : tensor<16x32xbf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 2}>> * tensor<32x16xbf16, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 2}>> -> tensor<16x16xf32, #mma>
    %39 = ttg.local_load %30 : !ttg.memdesc<16x32xbf16, #shared2, #smem> -> tensor<16x32xbf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 2}>>
    %40 = tt.dot %39, %37, %38 : tensor<16x32xbf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 2}>> * tensor<32x16xbf16, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 2}>> -> tensor<16x16xf32, #mma>
    %41 = arith.cmpf uno, %40, %40 : tensor<16x16xf32, #mma>
    %42 = arith.select %41, %cst, %40 : tensor<16x16xi1, #mma>, tensor<16x16xf32, #mma>
    %43 = tt.dot %28, %34, %42 : tensor<16x32xbf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 2}>> * tensor<32x16xbf16, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 2}>> -> tensor<16x16xf32, #mma>
    %44 = arith.addf %43, %cst : tensor<16x16xf32, #mma>
    %45 = ttg.convert_layout %44 : tensor<16x16xf32, #mma> -> tensor<16x16xf32, #blocked>
    %46 = arith.muli %3, %cst_0 : tensor<16x1xi32, #blocked>
    %47 = tt.splat %arg2 : !tt.ptr<f32> -> tensor<16x1x!tt.ptr<f32>, #blocked>
    %48 = tt.addptr %47, %46 : tensor<16x1x!tt.ptr<f32>, #blocked>, tensor<16x1xi32, #blocked>
    %49 = tt.broadcast %48 : tensor<16x1x!tt.ptr<f32>, #blocked> -> tensor<16x16x!tt.ptr<f32>, #blocked>
    %50 = tt.broadcast %21 : tensor<1x16xi32, #blocked> -> tensor<16x16xi32, #blocked>
    %51 = tt.addptr %49, %50 : tensor<16x16x!tt.ptr<f32>, #blocked>, tensor<16x16xi32, #blocked>
    tt.store %51, %45 : tensor<16x16x!tt.ptr<f32>, #blocked>
    tt.return
  }
}
