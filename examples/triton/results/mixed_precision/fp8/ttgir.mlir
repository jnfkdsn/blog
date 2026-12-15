#blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 32], warpsPerCTA = [4, 1], order = [1, 0]}>
#blocked1 = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [2, 16], warpsPerCTA = [4, 1], order = [1, 0]}>
#mma = #ttg.nvidia_mma<{versionMajor = 2, versionMinor = 0, warpsPerCTA = [2, 2], instrShape = [16, 8]}>
#shared = #ttg.swizzled_shared<{vec = 16, perPhase = 4, maxPhase = 2, order = [1, 0]}>
#shared1 = #ttg.swizzled_shared<{vec = 8, perPhase = 8, maxPhase = 2, order = [1, 0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:89", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @dot(%arg0: !tt.ptr<f8E4M3FN>, %arg1: !tt.ptr<f8E4M3FN>, %arg2: !tt.ptr<f32>) attributes {noinline = false} {
    %cst = arith.constant dense<32> : tensor<16x1xi32, #blocked>
    %cst_0 = arith.constant dense<16> : tensor<32x1xi32, #blocked1>
    %cst_1 = arith.constant dense<16> : tensor<16x1xi32, #blocked1>
    %cst_2 = arith.constant dense<0.000000e+00> : tensor<16x16xf32, #mma>
    %0 = tt.make_range {end = 16 : i32, start = 0 : i32} : tensor<16xi32, #ttg.slice<{dim = 1, parent = #blocked}>>
    %1 = tt.make_range {end = 16 : i32, start = 0 : i32} : tensor<16xi32, #ttg.slice<{dim = 1, parent = #blocked1}>>
    %2 = tt.expand_dims %0 {axis = 1 : i32} : tensor<16xi32, #ttg.slice<{dim = 1, parent = #blocked}>> -> tensor<16x1xi32, #blocked>
    %3 = tt.expand_dims %1 {axis = 1 : i32} : tensor<16xi32, #ttg.slice<{dim = 1, parent = #blocked1}>> -> tensor<16x1xi32, #blocked1>
    %4 = arith.muli %2, %cst : tensor<16x1xi32, #blocked>
    %5 = tt.splat %arg0 : !tt.ptr<f8E4M3FN> -> tensor<16x1x!tt.ptr<f8E4M3FN>, #blocked>
    %6 = tt.addptr %5, %4 : tensor<16x1x!tt.ptr<f8E4M3FN>, #blocked>, tensor<16x1xi32, #blocked>
    %7 = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked}>>
    %8 = tt.expand_dims %7 {axis = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked}>> -> tensor<1x32xi32, #blocked>
    %9 = tt.broadcast %6 : tensor<16x1x!tt.ptr<f8E4M3FN>, #blocked> -> tensor<16x32x!tt.ptr<f8E4M3FN>, #blocked>
    %10 = tt.broadcast %8 : tensor<1x32xi32, #blocked> -> tensor<16x32xi32, #blocked>
    %11 = tt.addptr %9, %10 : tensor<16x32x!tt.ptr<f8E4M3FN>, #blocked>, tensor<16x32xi32, #blocked>
    %12 = tt.load %11 : tensor<16x32x!tt.ptr<f8E4M3FN>, #blocked>
    %13 = ttg.local_alloc %12 : (tensor<16x32xf8E4M3FN, #blocked>) -> !ttg.memdesc<16x32xf8E4M3FN, #shared, #smem>
    %14 = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked1}>>
    %15 = tt.expand_dims %14 {axis = 1 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked1}>> -> tensor<32x1xi32, #blocked1>
    %16 = arith.muli %15, %cst_0 : tensor<32x1xi32, #blocked1>
    %17 = tt.splat %arg1 : !tt.ptr<f8E4M3FN> -> tensor<32x1x!tt.ptr<f8E4M3FN>, #blocked1>
    %18 = tt.addptr %17, %16 : tensor<32x1x!tt.ptr<f8E4M3FN>, #blocked1>, tensor<32x1xi32, #blocked1>
    %19 = tt.make_range {end = 16 : i32, start = 0 : i32} : tensor<16xi32, #ttg.slice<{dim = 0, parent = #blocked1}>>
    %20 = tt.expand_dims %19 {axis = 0 : i32} : tensor<16xi32, #ttg.slice<{dim = 0, parent = #blocked1}>> -> tensor<1x16xi32, #blocked1>
    %21 = tt.broadcast %18 : tensor<32x1x!tt.ptr<f8E4M3FN>, #blocked1> -> tensor<32x16x!tt.ptr<f8E4M3FN>, #blocked1>
    %22 = tt.broadcast %20 : tensor<1x16xi32, #blocked1> -> tensor<32x16xi32, #blocked1>
    %23 = tt.addptr %21, %22 : tensor<32x16x!tt.ptr<f8E4M3FN>, #blocked1>, tensor<32x16xi32, #blocked1>
    %24 = tt.load %23 : tensor<32x16x!tt.ptr<f8E4M3FN>, #blocked1>
    %25 = ttg.local_alloc %24 : (tensor<32x16xf8E4M3FN, #blocked1>) -> !ttg.memdesc<32x16xf8E4M3FN, #shared1, #smem>
    %26 = ttg.local_load %13 : !ttg.memdesc<16x32xf8E4M3FN, #shared, #smem> -> tensor<16x32xf8E4M3FN, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 4}>>
    %27 = ttg.local_load %25 : !ttg.memdesc<32x16xf8E4M3FN, #shared1, #smem> -> tensor<32x16xf8E4M3FN, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 4}>>
    %28 = tt.dot %26, %27, %cst_2 : tensor<16x32xf8E4M3FN, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 4}>> * tensor<32x16xf8E4M3FN, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 4}>> -> tensor<16x16xf32, #mma>
    %29 = ttg.convert_layout %28 : tensor<16x16xf32, #mma> -> tensor<16x16xf32, #blocked1>
    %30 = arith.muli %3, %cst_1 : tensor<16x1xi32, #blocked1>
    %31 = tt.splat %arg2 : !tt.ptr<f32> -> tensor<16x1x!tt.ptr<f32>, #blocked1>
    %32 = tt.addptr %31, %30 : tensor<16x1x!tt.ptr<f32>, #blocked1>, tensor<16x1xi32, #blocked1>
    %33 = tt.broadcast %32 : tensor<16x1x!tt.ptr<f32>, #blocked1> -> tensor<16x16x!tt.ptr<f32>, #blocked1>
    %34 = tt.broadcast %20 : tensor<1x16xi32, #blocked1> -> tensor<16x16xi32, #blocked1>
    %35 = tt.addptr %33, %34 : tensor<16x16x!tt.ptr<f32>, #blocked1>, tensor<16x16xi32, #blocked1>
    tt.store %35, %29 : tensor<16x16x!tt.ptr<f32>, #blocked1>
    tt.return
  }
}
