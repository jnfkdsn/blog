#blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [32, 1], warpsPerCTA = [4, 1], order = [1, 0]}>
#blocked1 = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [2, 16], warpsPerCTA = [4, 1], order = [1, 0]}>
#blocked2 = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
#blocked3 = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [32, 1], warpsPerCTA = [4, 1], order = [0, 1]}>
#blocked4 = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 32], warpsPerCTA = [1, 4], order = [0, 1]}>
#blocked5 = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 32], warpsPerCTA = [2, 2], order = [1, 0]}>
#blocked6 = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [16, 2], warpsPerCTA = [4, 1], order = [1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:89", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @scaled(%arg0: !tt.ptr<f8E4M3FN>, %arg1: !tt.ptr<f8E4M3FN>, %arg2: !tt.ptr<i8>, %arg3: !tt.ptr<i8>, %arg4: !tt.ptr<f32>) attributes {noinline = false} {
    %cst = arith.constant dense<16> : tensor<16x1xi32, #blocked>
    %cst_0 = arith.constant dense<0.000000e+00> : tensor<16x16xf32, #blocked1>
    %cst_1 = arith.constant dense<2> : tensor<16x1xi32, #blocked>
    %cst_2 = arith.constant dense<16> : tensor<64x1xi32, #blocked>
    %cst_3 = arith.constant dense<64> : tensor<16x1xi32, #blocked>
    %0 = tt.make_range {end = 16 : i32, start = 0 : i32} : tensor<16xi32, #blocked2>
    %1 = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #blocked2>
    %2 = tt.make_range {end = 2 : i32, start = 0 : i32} : tensor<2xi32, #blocked2>
    %3 = ttg.convert_layout %0 : tensor<16xi32, #blocked2> -> tensor<16xi32, #ttg.slice<{dim = 1, parent = #blocked3}>>
    %4 = tt.expand_dims %3 {axis = 1 : i32} : tensor<16xi32, #ttg.slice<{dim = 1, parent = #blocked3}>> -> tensor<16x1xi32, #blocked3>
    %5 = ttg.convert_layout %4 : tensor<16x1xi32, #blocked3> -> tensor<16x1xi32, #blocked>
    %6 = arith.muli %5, %cst_3 : tensor<16x1xi32, #blocked>
    %7 = tt.splat %arg0 : !tt.ptr<f8E4M3FN> -> tensor<16x1x!tt.ptr<f8E4M3FN>, #blocked>
    %8 = tt.addptr %7, %6 : tensor<16x1x!tt.ptr<f8E4M3FN>, #blocked>, tensor<16x1xi32, #blocked>
    %9 = ttg.convert_layout %1 : tensor<64xi32, #blocked2> -> tensor<64xi32, #ttg.slice<{dim = 0, parent = #blocked4}>>
    %10 = tt.expand_dims %9 {axis = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 0, parent = #blocked4}>> -> tensor<1x64xi32, #blocked4>
    %11 = ttg.convert_layout %10 : tensor<1x64xi32, #blocked4> -> tensor<1x64xi32, #blocked5>
    %12 = tt.broadcast %8 : tensor<16x1x!tt.ptr<f8E4M3FN>, #blocked> -> tensor<16x64x!tt.ptr<f8E4M3FN>, #blocked>
    %13 = ttg.convert_layout %12 : tensor<16x64x!tt.ptr<f8E4M3FN>, #blocked> -> tensor<16x64x!tt.ptr<f8E4M3FN>, #blocked5>
    %14 = tt.broadcast %11 : tensor<1x64xi32, #blocked5> -> tensor<16x64xi32, #blocked5>
    %15 = tt.addptr %13, %14 : tensor<16x64x!tt.ptr<f8E4M3FN>, #blocked5>, tensor<16x64xi32, #blocked5>
    %16 = tt.load %15 : tensor<16x64x!tt.ptr<f8E4M3FN>, #blocked5>
    %17 = ttg.convert_layout %1 : tensor<64xi32, #blocked2> -> tensor<64xi32, #ttg.slice<{dim = 1, parent = #blocked3}>>
    %18 = tt.expand_dims %17 {axis = 1 : i32} : tensor<64xi32, #ttg.slice<{dim = 1, parent = #blocked3}>> -> tensor<64x1xi32, #blocked3>
    %19 = ttg.convert_layout %18 : tensor<64x1xi32, #blocked3> -> tensor<64x1xi32, #blocked>
    %20 = arith.muli %19, %cst_2 : tensor<64x1xi32, #blocked>
    %21 = tt.splat %arg1 : !tt.ptr<f8E4M3FN> -> tensor<64x1x!tt.ptr<f8E4M3FN>, #blocked>
    %22 = tt.addptr %21, %20 : tensor<64x1x!tt.ptr<f8E4M3FN>, #blocked>, tensor<64x1xi32, #blocked>
    %23 = ttg.convert_layout %0 : tensor<16xi32, #blocked2> -> tensor<16xi32, #ttg.slice<{dim = 0, parent = #blocked4}>>
    %24 = tt.expand_dims %23 {axis = 0 : i32} : tensor<16xi32, #ttg.slice<{dim = 0, parent = #blocked4}>> -> tensor<1x16xi32, #blocked4>
    %25 = ttg.convert_layout %24 : tensor<1x16xi32, #blocked4> -> tensor<1x16xi32, #blocked1>
    %26 = tt.broadcast %22 : tensor<64x1x!tt.ptr<f8E4M3FN>, #blocked> -> tensor<64x16x!tt.ptr<f8E4M3FN>, #blocked>
    %27 = ttg.convert_layout %26 : tensor<64x16x!tt.ptr<f8E4M3FN>, #blocked> -> tensor<64x16x!tt.ptr<f8E4M3FN>, #blocked1>
    %28 = tt.broadcast %25 : tensor<1x16xi32, #blocked1> -> tensor<64x16xi32, #blocked1>
    %29 = tt.addptr %27, %28 : tensor<64x16x!tt.ptr<f8E4M3FN>, #blocked1>, tensor<64x16xi32, #blocked1>
    %30 = tt.load %29 : tensor<64x16x!tt.ptr<f8E4M3FN>, #blocked1>
    %31 = arith.muli %5, %cst_1 : tensor<16x1xi32, #blocked>
    %32 = tt.splat %arg2 : !tt.ptr<i8> -> tensor<16x1x!tt.ptr<i8>, #blocked>
    %33 = tt.addptr %32, %31 : tensor<16x1x!tt.ptr<i8>, #blocked>, tensor<16x1xi32, #blocked>
    %34 = ttg.convert_layout %2 : tensor<2xi32, #blocked2> -> tensor<2xi32, #ttg.slice<{dim = 0, parent = #blocked4}>>
    %35 = tt.expand_dims %34 {axis = 0 : i32} : tensor<2xi32, #ttg.slice<{dim = 0, parent = #blocked4}>> -> tensor<1x2xi32, #blocked4>
    %36 = ttg.convert_layout %35 : tensor<1x2xi32, #blocked4> -> tensor<1x2xi32, #blocked6>
    %37 = tt.broadcast %33 : tensor<16x1x!tt.ptr<i8>, #blocked> -> tensor<16x2x!tt.ptr<i8>, #blocked>
    %38 = ttg.convert_layout %37 : tensor<16x2x!tt.ptr<i8>, #blocked> -> tensor<16x2x!tt.ptr<i8>, #blocked6>
    %39 = tt.broadcast %36 : tensor<1x2xi32, #blocked6> -> tensor<16x2xi32, #blocked6>
    %40 = tt.addptr %38, %39 : tensor<16x2x!tt.ptr<i8>, #blocked6>, tensor<16x2xi32, #blocked6>
    %41 = tt.load %40 : tensor<16x2x!tt.ptr<i8>, #blocked6>
    %42 = tt.splat %arg3 : !tt.ptr<i8> -> tensor<16x1x!tt.ptr<i8>, #blocked>
    %43 = tt.addptr %42, %31 : tensor<16x1x!tt.ptr<i8>, #blocked>, tensor<16x1xi32, #blocked>
    %44 = tt.broadcast %43 : tensor<16x1x!tt.ptr<i8>, #blocked> -> tensor<16x2x!tt.ptr<i8>, #blocked>
    %45 = ttg.convert_layout %44 : tensor<16x2x!tt.ptr<i8>, #blocked> -> tensor<16x2x!tt.ptr<i8>, #blocked6>
    %46 = tt.addptr %45, %39 : tensor<16x2x!tt.ptr<i8>, #blocked6>, tensor<16x2xi32, #blocked6>
    %47 = tt.load %46 : tensor<16x2x!tt.ptr<i8>, #blocked6>
    %48 = tt.dot_scaled %16 scale %41, %30 scale %47, %cst_0 lhs = e4m3 rhs = e4m3 {fastMath = false} : tensor<16x64xf8E4M3FN, #blocked5>, tensor<16x2xi8, #blocked6> * tensor<64x16xf8E4M3FN, #blocked1>, tensor<16x2xi8, #blocked6> -> tensor<16x16xf32, #blocked1>
    %49 = arith.muli %5, %cst : tensor<16x1xi32, #blocked>
    %50 = tt.splat %arg4 : !tt.ptr<f32> -> tensor<16x1x!tt.ptr<f32>, #blocked>
    %51 = tt.addptr %50, %49 : tensor<16x1x!tt.ptr<f32>, #blocked>, tensor<16x1xi32, #blocked>
    %52 = tt.broadcast %51 : tensor<16x1x!tt.ptr<f32>, #blocked> -> tensor<16x16x!tt.ptr<f32>, #blocked>
    %53 = ttg.convert_layout %52 : tensor<16x16x!tt.ptr<f32>, #blocked> -> tensor<16x16x!tt.ptr<f32>, #blocked1>
    %54 = tt.broadcast %25 : tensor<1x16xi32, #blocked1> -> tensor<16x16xi32, #blocked1>
    %55 = tt.addptr %53, %54 : tensor<16x16x!tt.ptr<f32>, #blocked1>, tensor<16x16xi32, #blocked1>
    tt.store %55, %48 : tensor<16x16x!tt.ptr<f32>, #blocked1>
    tt.return
  }
}

