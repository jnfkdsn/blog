#blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [2, 16], warpsPerCTA = [4, 1], order = [1, 0]}>
#blocked1 = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 32], warpsPerCTA = [2, 2], order = [1, 0]}>
#blocked2 = #ttg.blocked<{sizePerThread = [1, 1, 1], threadsPerWarp = [1, 1, 32], warpsPerCTA = [2, 2, 1], order = [2, 1, 0]}>
#linear = #ttg.linear<{register = [[0, 0, 1], [0, 0, 2], [0, 0, 16], [1, 0, 0]], lane = [[0, 0, 4], [0, 0, 8], [0, 1, 0], [0, 2, 0], [0, 4, 0]], warp = [[0, 8, 0], [0, 0, 0]], block = []}>
#linear1 = #ttg.linear<{register = [[0, 0, 1], [0, 0, 2], [8, 0, 0], [0, 0, 16], [0, 1, 0]], lane = [[0, 0, 4], [0, 0, 8], [1, 0, 0], [2, 0, 0], [4, 0, 0]], warp = [[0, 0, 0], [0, 0, 0]], block = []}>
#linear2 = #ttg.linear<{register = [[0, 1]], lane = [[1, 0], [2, 0], [4, 0], [8, 0], [0, 0]], warp = [[0, 0], [0, 0]], block = []}>
#linear3 = #ttg.linear<{register = [[0, 1]], lane = [[0, 0], [0, 0], [1, 0], [2, 0], [4, 0]], warp = [[8, 0], [0, 0]], block = []}>
#linear4 = #ttg.linear<{register = [[0, 1, 0], [0, 2, 0], [0, 16, 0], [1, 0, 0]], lane = [[0, 4, 0], [0, 8, 0], [0, 0, 1], [0, 0, 2], [0, 0, 4]], warp = [[0, 0, 8], [0, 0, 0]], block = []}>
#mma = #ttg.nvidia_mma<{versionMajor = 2, versionMinor = 0, warpsPerCTA = [2, 2], instrShape = [16, 8]}>
#shared = #ttg.swizzled_shared<{vec = 16, perPhase = 2, maxPhase = 4, order = [1, 0]}>
#shared1 = #ttg.swizzled_shared<{vec = 8, perPhase = 8, maxPhase = 2, order = [1, 0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:89", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @scaled(%arg0: !tt.ptr<f8E4M3FN>, %arg1: !tt.ptr<f8E4M3FN>, %arg2: !tt.ptr<i8>, %arg3: !tt.ptr<i8>, %arg4: !tt.ptr<f32>) attributes {noinline = false} {
    %cst = arith.constant dense<-1> : tensor<2x16xi8, #ttg.slice<{dim = 2, parent = #linear}>>
    %cst_0 = arith.constant dense<7> : tensor<2x16xi16, #ttg.slice<{dim = 2, parent = #linear}>>
    %cst_1 = arith.constant dense<-1> : tensor<16x2xi8, #ttg.slice<{dim = 2, parent = #linear1}>>
    %cst_2 = arith.constant dense<7> : tensor<16x2xi16, #ttg.slice<{dim = 2, parent = #linear1}>>
    %cst_3 = arith.constant dense<0x7FC0> : tensor<16x64xbf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 4}>>
    %cst_4 = arith.constant dense<0x7FC0> : tensor<64x16xbf16, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 4}>>
    %cst_5 = arith.constant dense<16> : tensor<16x1xi32, #blocked>
    %cst_6 = arith.constant dense<16> : tensor<64x1xi32, #blocked>
    %cst_7 = arith.constant dense<64> : tensor<16x1xi32, #blocked1>
    %cst_8 = arith.constant dense<0.000000e+00> : tensor<16x16xf32, #mma>
    %cst_9 = arith.constant dense<2> : tensor<16x1xi32, #ttg.slice<{dim = 2, parent = #blocked2}>>
    %cst_10 = arith.constant dense<2> : tensor<16x1xi32, #linear2>
    %0 = tt.make_range {end = 16 : i32, start = 0 : i32} : tensor<16xi32, #ttg.slice<{dim = 1, parent = #blocked1}>>
    %1 = tt.make_range {end = 16 : i32, start = 0 : i32} : tensor<16xi32, #ttg.slice<{dim = 1, parent = #ttg.slice<{dim = 2, parent = #blocked2}>}>>
    %2 = tt.make_range {end = 16 : i32, start = 0 : i32} : tensor<16xi32, #ttg.slice<{dim = 1, parent = #linear2}>>
    %3 = tt.make_range {end = 16 : i32, start = 0 : i32} : tensor<16xi32, #ttg.slice<{dim = 1, parent = #blocked}>>
    %4 = tt.expand_dims %0 {axis = 1 : i32} : tensor<16xi32, #ttg.slice<{dim = 1, parent = #blocked1}>> -> tensor<16x1xi32, #blocked1>
    %5 = tt.expand_dims %1 {axis = 1 : i32} : tensor<16xi32, #ttg.slice<{dim = 1, parent = #ttg.slice<{dim = 2, parent = #blocked2}>}>> -> tensor<16x1xi32, #ttg.slice<{dim = 2, parent = #blocked2}>>
    %6 = tt.expand_dims %2 {axis = 1 : i32} : tensor<16xi32, #ttg.slice<{dim = 1, parent = #linear2}>> -> tensor<16x1xi32, #linear2>
    %7 = tt.expand_dims %3 {axis = 1 : i32} : tensor<16xi32, #ttg.slice<{dim = 1, parent = #blocked}>> -> tensor<16x1xi32, #blocked>
    %8 = arith.muli %4, %cst_7 : tensor<16x1xi32, #blocked1>
    %9 = tt.splat %arg0 : !tt.ptr<f8E4M3FN> -> tensor<16x1x!tt.ptr<f8E4M3FN>, #blocked1>
    %10 = tt.addptr %9, %8 : tensor<16x1x!tt.ptr<f8E4M3FN>, #blocked1>, tensor<16x1xi32, #blocked1>
    %11 = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 0, parent = #blocked1}>>
    %12 = tt.expand_dims %11 {axis = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 0, parent = #blocked1}>> -> tensor<1x64xi32, #blocked1>
    %13 = tt.broadcast %10 : tensor<16x1x!tt.ptr<f8E4M3FN>, #blocked1> -> tensor<16x64x!tt.ptr<f8E4M3FN>, #blocked1>
    %14 = tt.broadcast %12 : tensor<1x64xi32, #blocked1> -> tensor<16x64xi32, #blocked1>
    %15 = tt.addptr %13, %14 : tensor<16x64x!tt.ptr<f8E4M3FN>, #blocked1>, tensor<16x64xi32, #blocked1>
    %16 = tt.load %15 : tensor<16x64x!tt.ptr<f8E4M3FN>, #blocked1>
    %17 = ttg.local_alloc %16 : (tensor<16x64xf8E4M3FN, #blocked1>) -> !ttg.memdesc<16x64xf8E4M3FN, #shared, #smem>
    %18 = ttg.local_load %17 : !ttg.memdesc<16x64xf8E4M3FN, #shared, #smem> -> tensor<16x64xf8E4M3FN, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 4}>>
    %19 = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 1, parent = #blocked}>>
    %20 = tt.expand_dims %19 {axis = 1 : i32} : tensor<64xi32, #ttg.slice<{dim = 1, parent = #blocked}>> -> tensor<64x1xi32, #blocked>
    %21 = arith.muli %20, %cst_6 : tensor<64x1xi32, #blocked>
    %22 = tt.splat %arg1 : !tt.ptr<f8E4M3FN> -> tensor<64x1x!tt.ptr<f8E4M3FN>, #blocked>
    %23 = tt.addptr %22, %21 : tensor<64x1x!tt.ptr<f8E4M3FN>, #blocked>, tensor<64x1xi32, #blocked>
    %24 = tt.make_range {end = 16 : i32, start = 0 : i32} : tensor<16xi32, #ttg.slice<{dim = 0, parent = #blocked}>>
    %25 = tt.expand_dims %24 {axis = 0 : i32} : tensor<16xi32, #ttg.slice<{dim = 0, parent = #blocked}>> -> tensor<1x16xi32, #blocked>
    %26 = tt.broadcast %23 : tensor<64x1x!tt.ptr<f8E4M3FN>, #blocked> -> tensor<64x16x!tt.ptr<f8E4M3FN>, #blocked>
    %27 = tt.broadcast %25 : tensor<1x16xi32, #blocked> -> tensor<64x16xi32, #blocked>
    %28 = tt.addptr %26, %27 : tensor<64x16x!tt.ptr<f8E4M3FN>, #blocked>, tensor<64x16xi32, #blocked>
    %29 = tt.load %28 : tensor<64x16x!tt.ptr<f8E4M3FN>, #blocked>
    %30 = ttg.local_alloc %29 : (tensor<64x16xf8E4M3FN, #blocked>) -> !ttg.memdesc<64x16xf8E4M3FN, #shared1, #smem>
    %31 = ttg.local_load %30 : !ttg.memdesc<64x16xf8E4M3FN, #shared1, #smem> -> tensor<64x16xf8E4M3FN, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 4}>>
    %32 = arith.muli %5, %cst_9 : tensor<16x1xi32, #ttg.slice<{dim = 2, parent = #blocked2}>>
    %33 = arith.muli %6, %cst_10 : tensor<16x1xi32, #linear2>
    %34 = tt.splat %arg2 : !tt.ptr<i8> -> tensor<16x1x!tt.ptr<i8>, #ttg.slice<{dim = 2, parent = #blocked2}>>
    %35 = tt.addptr %34, %32 : tensor<16x1x!tt.ptr<i8>, #ttg.slice<{dim = 2, parent = #blocked2}>>, tensor<16x1xi32, #ttg.slice<{dim = 2, parent = #blocked2}>>
    %36 = tt.make_range {end = 2 : i32, start = 0 : i32} : tensor<2xi32, #ttg.slice<{dim = 0, parent = #ttg.slice<{dim = 2, parent = #blocked2}>}>>
    %37 = tt.make_range {end = 2 : i32, start = 0 : i32} : tensor<2xi32, #ttg.slice<{dim = 0, parent = #linear2}>>
    %38 = tt.expand_dims %36 {axis = 0 : i32} : tensor<2xi32, #ttg.slice<{dim = 0, parent = #ttg.slice<{dim = 2, parent = #blocked2}>}>> -> tensor<1x2xi32, #ttg.slice<{dim = 2, parent = #blocked2}>>
    %39 = tt.expand_dims %37 {axis = 0 : i32} : tensor<2xi32, #ttg.slice<{dim = 0, parent = #linear2}>> -> tensor<1x2xi32, #linear2>
    %40 = tt.broadcast %35 : tensor<16x1x!tt.ptr<i8>, #ttg.slice<{dim = 2, parent = #blocked2}>> -> tensor<16x2x!tt.ptr<i8>, #ttg.slice<{dim = 2, parent = #blocked2}>>
    %41 = tt.broadcast %38 : tensor<1x2xi32, #ttg.slice<{dim = 2, parent = #blocked2}>> -> tensor<16x2xi32, #ttg.slice<{dim = 2, parent = #blocked2}>>
    %42 = tt.broadcast %39 : tensor<1x2xi32, #linear2> -> tensor<16x2xi32, #linear2>
    %43 = tt.addptr %40, %41 : tensor<16x2x!tt.ptr<i8>, #ttg.slice<{dim = 2, parent = #blocked2}>>, tensor<16x2xi32, #ttg.slice<{dim = 2, parent = #blocked2}>>
    %44 = tt.load %43 : tensor<16x2x!tt.ptr<i8>, #ttg.slice<{dim = 2, parent = #blocked2}>>
    %45 = ttg.convert_layout %44 : tensor<16x2xi8, #ttg.slice<{dim = 2, parent = #blocked2}>> -> tensor<16x2xi8, #ttg.slice<{dim = 2, parent = #linear1}>>
    %46 = tt.splat %arg3 : !tt.ptr<i8> -> tensor<16x1x!tt.ptr<i8>, #linear2>
    %47 = tt.addptr %46, %33 : tensor<16x1x!tt.ptr<i8>, #linear2>, tensor<16x1xi32, #linear2>
    %48 = tt.broadcast %47 : tensor<16x1x!tt.ptr<i8>, #linear2> -> tensor<16x2x!tt.ptr<i8>, #linear2>
    %49 = tt.addptr %48, %42 : tensor<16x2x!tt.ptr<i8>, #linear2>, tensor<16x2xi32, #linear2>
    %50 = tt.load %49 : tensor<16x2x!tt.ptr<i8>, #linear2>
    %51 = ttg.convert_layout %50 : tensor<16x2xi8, #linear2> -> tensor<16x2xi8, #linear3>
    %52 = tt.trans %51 {order = array<i32: 1, 0>} : tensor<16x2xi8, #linear3> -> tensor<2x16xi8, #ttg.slice<{dim = 2, parent = #linear}>>
    %53 = tt.fp_to_fp %18 : tensor<16x64xf8E4M3FN, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 4}>> -> tensor<16x64xbf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 4}>>
    %54 = arith.extui %45 : tensor<16x2xi8, #ttg.slice<{dim = 2, parent = #linear1}>> to tensor<16x2xi16, #ttg.slice<{dim = 2, parent = #linear1}>>
    %55 = arith.shli %54, %cst_2 : tensor<16x2xi16, #ttg.slice<{dim = 2, parent = #linear1}>>
    %56 = tt.bitcast %55 : tensor<16x2xi16, #ttg.slice<{dim = 2, parent = #linear1}>> -> tensor<16x2xbf16, #ttg.slice<{dim = 2, parent = #linear1}>>
    %57 = tt.expand_dims %56 {axis = 2 : i32} : tensor<16x2xbf16, #ttg.slice<{dim = 2, parent = #linear1}>> -> tensor<16x2x1xbf16, #linear1>
    %58 = tt.broadcast %57 : tensor<16x2x1xbf16, #linear1> -> tensor<16x2x32xbf16, #linear1>
    %59 = tt.reshape %58 : tensor<16x2x32xbf16, #linear1> -> tensor<16x64xbf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 4}>>
    %60 = arith.mulf %53, %59 : tensor<16x64xbf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 4}>>
    %61 = arith.cmpi eq, %45, %cst_1 : tensor<16x2xi8, #ttg.slice<{dim = 2, parent = #linear1}>>
    %62 = tt.expand_dims %61 {axis = 2 : i32} : tensor<16x2xi1, #ttg.slice<{dim = 2, parent = #linear1}>> -> tensor<16x2x1xi1, #linear1>
    %63 = tt.broadcast %62 : tensor<16x2x1xi1, #linear1> -> tensor<16x2x32xi1, #linear1>
    %64 = tt.reshape %63 : tensor<16x2x32xi1, #linear1> -> tensor<16x64xi1, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 4}>>
    %65 = arith.select %64, %cst_3, %60 : tensor<16x64xi1, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 4}>>, tensor<16x64xbf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 4}>>
    %66 = tt.fp_to_fp %31 : tensor<64x16xf8E4M3FN, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 4}>> -> tensor<64x16xbf16, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 4}>>
    %67 = arith.extui %52 : tensor<2x16xi8, #ttg.slice<{dim = 2, parent = #linear}>> to tensor<2x16xi16, #ttg.slice<{dim = 2, parent = #linear}>>
    %68 = arith.shli %67, %cst_0 : tensor<2x16xi16, #ttg.slice<{dim = 2, parent = #linear}>>
    %69 = tt.bitcast %68 : tensor<2x16xi16, #ttg.slice<{dim = 2, parent = #linear}>> -> tensor<2x16xbf16, #ttg.slice<{dim = 2, parent = #linear}>>
    %70 = tt.expand_dims %69 {axis = 2 : i32} : tensor<2x16xbf16, #ttg.slice<{dim = 2, parent = #linear}>> -> tensor<2x16x1xbf16, #linear>
    %71 = tt.broadcast %70 : tensor<2x16x1xbf16, #linear> -> tensor<2x16x32xbf16, #linear>
    %72 = tt.trans %71 {order = array<i32: 0, 2, 1>} : tensor<2x16x32xbf16, #linear> -> tensor<2x32x16xbf16, #linear4>
    %73 = tt.reshape %72 : tensor<2x32x16xbf16, #linear4> -> tensor<64x16xbf16, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 4}>>
    %74 = arith.mulf %66, %73 : tensor<64x16xbf16, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 4}>>
    %75 = arith.cmpi eq, %52, %cst : tensor<2x16xi8, #ttg.slice<{dim = 2, parent = #linear}>>
    %76 = tt.expand_dims %75 {axis = 2 : i32} : tensor<2x16xi1, #ttg.slice<{dim = 2, parent = #linear}>> -> tensor<2x16x1xi1, #linear>
    %77 = tt.broadcast %76 : tensor<2x16x1xi1, #linear> -> tensor<2x16x32xi1, #linear>
    %78 = tt.trans %77 {order = array<i32: 0, 2, 1>} : tensor<2x16x32xi1, #linear> -> tensor<2x32x16xi1, #linear4>
    %79 = tt.reshape %78 : tensor<2x32x16xi1, #linear4> -> tensor<64x16xi1, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 4}>>
    %80 = arith.select %79, %cst_4, %74 : tensor<64x16xi1, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 4}>>, tensor<64x16xbf16, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 4}>>
    %81 = tt.dot %65, %80, %cst_8 : tensor<16x64xbf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 4}>> * tensor<64x16xbf16, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 4}>> -> tensor<16x16xf32, #mma>
    %82 = ttg.convert_layout %81 : tensor<16x16xf32, #mma> -> tensor<16x16xf32, #blocked>
    %83 = arith.muli %7, %cst_5 : tensor<16x1xi32, #blocked>
    %84 = tt.splat %arg4 : !tt.ptr<f32> -> tensor<16x1x!tt.ptr<f32>, #blocked>
    %85 = tt.addptr %84, %83 : tensor<16x1x!tt.ptr<f32>, #blocked>, tensor<16x1xi32, #blocked>
    %86 = tt.broadcast %85 : tensor<16x1x!tt.ptr<f32>, #blocked> -> tensor<16x16x!tt.ptr<f32>, #blocked>
    %87 = tt.broadcast %25 : tensor<1x16xi32, #blocked> -> tensor<16x16xi32, #blocked>
    %88 = tt.addptr %86, %87 : tensor<16x16x!tt.ptr<f32>, #blocked>, tensor<16x16xi32, #blocked>
    tt.store %88, %82 : tensor<16x16x!tt.ptr<f32>, #blocked>
    tt.return
  }
}
