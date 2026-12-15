#blocked = #ttg.blocked<{sizePerThread = [1, 2], threadsPerWarp = [32, 1], warpsPerCTA = [2, 1], order = [1, 0]}>
#blocked1 = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [32, 1], warpsPerCTA = [1, 2], order = [1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 2 : i32, ttg.shared = 2048 : i32, ttg.target = "cuda:89", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @shared_repeated(%arg0: !tt.ptr<f32> {tt.divisibility = 16 : i32}, %arg1: !tt.ptr<f32> {tt.divisibility = 16 : i32}) {
    %0 = tt.make_range {end = 512 : i32, start = 0 : i32} : tensor<512xi32, #ttg.slice<{dim = 1, parent = #blocked}>>
    %1 = tt.make_range {end = 2 : i32, start = 0 : i32} : tensor<2xi32, #ttg.slice<{dim = 0, parent = #blocked}>>
    %2 = tt.expand_dims %0 {axis = 1 : i32} : tensor<512xi32, #ttg.slice<{dim = 1, parent = #blocked}>> -> tensor<512x1xi32, #blocked>
    %3 = tt.expand_dims %1 {axis = 0 : i32} : tensor<2xi32, #ttg.slice<{dim = 0, parent = #blocked}>> -> tensor<1x2xi32, #blocked>
    %4 = tt.broadcast %2 : tensor<512x1xi32, #blocked> -> tensor<512x2xi32, #blocked>
    %5 = tt.broadcast %3 : tensor<1x2xi32, #blocked> -> tensor<512x2xi32, #blocked>
    %cst = arith.constant dense<2> : tensor<512x2xi32, #blocked>
    %6 = arith.muli %4, %cst : tensor<512x2xi32, #blocked>
    %7 = arith.addi %6, %5 : tensor<512x2xi32, #blocked>
    %8 = tt.splat %arg0 : !tt.ptr<f32> -> tensor<512x2x!tt.ptr<f32>, #blocked>
    %9 = tt.addptr %8, %7 : tensor<512x2x!tt.ptr<f32>, #blocked>, tensor<512x2xi32, #blocked>
    %10 = tt.load %9 : tensor<512x2x!tt.ptr<f32>, #blocked>
    %11 = ttg.convert_layout %10 {allocation.offset = 0 : i32} : tensor<512x2xf32, #blocked> -> tensor<512x2xf32, #blocked1>
    %12 = tt.make_range {end = 512 : i32, start = 0 : i32} : tensor<512xi32, #ttg.slice<{dim = 1, parent = #blocked1}>>
    %13 = tt.make_range {end = 2 : i32, start = 0 : i32} : tensor<2xi32, #ttg.slice<{dim = 0, parent = #blocked1}>>
    %14 = tt.expand_dims %12 {axis = 1 : i32} : tensor<512xi32, #ttg.slice<{dim = 1, parent = #blocked1}>> -> tensor<512x1xi32, #blocked1>
    %15 = tt.expand_dims %13 {axis = 0 : i32} : tensor<2xi32, #ttg.slice<{dim = 0, parent = #blocked1}>> -> tensor<1x2xi32, #blocked1>
    %16 = tt.broadcast %14 : tensor<512x1xi32, #blocked1> -> tensor<512x2xi32, #blocked1>
    %17 = tt.broadcast %15 : tensor<1x2xi32, #blocked1> -> tensor<512x2xi32, #blocked1>
    %cst_0 = arith.constant dense<2> : tensor<512x2xi32, #blocked1>
    %18 = arith.muli %16, %cst_0 : tensor<512x2xi32, #blocked1>
    %19 = arith.addi %18, %17 : tensor<512x2xi32, #blocked1>
    %20 = tt.splat %arg1 : !tt.ptr<f32> -> tensor<512x2x!tt.ptr<f32>, #blocked1>
    %21 = tt.addptr %20, %19 : tensor<512x2x!tt.ptr<f32>, #blocked1>, tensor<512x2xi32, #blocked1>
    tt.store %21, %11 : tensor<512x2x!tt.ptr<f32>, #blocked1>
    tt.return
  }
}

