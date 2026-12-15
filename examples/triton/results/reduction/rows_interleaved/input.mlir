#linear = #ttg.linear<{register = [], lane = [[0, 1], [1, 0], [0, 2], [2, 0], [0, 4]], warp = [[0, 8], [0, 16]], block = []}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:89", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @reduce_matrix(%arg0: !tt.ptr<f32>, %arg1: !tt.ptr<f32>, %arg2: i32, %arg3: i32) attributes {noinline = false} {
    %cst = arith.constant dense<32> : tensor<4x1xi32, #linear>
    %cst_0 = arith.constant dense<0.000000e+00> : tensor<4x32xf32, #linear>
    %0 = tt.make_range {end = 4 : i32, start = 0 : i32} : tensor<4xi32, #ttg.slice<{dim = 1, parent = #linear}>>
    %1 = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #linear}>>
    %2 = tt.expand_dims %0 {axis = 1 : i32} : tensor<4xi32, #ttg.slice<{dim = 1, parent = #linear}>> -> tensor<4x1xi32, #linear>
    %3 = arith.muli %2, %cst : tensor<4x1xi32, #linear>
    %4 = tt.splat %arg0 : !tt.ptr<f32> -> tensor<4x1x!tt.ptr<f32>, #linear>
    %5 = tt.addptr %4, %3 : tensor<4x1x!tt.ptr<f32>, #linear>, tensor<4x1xi32, #linear>
    %6 = tt.expand_dims %1 {axis = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #linear}>> -> tensor<1x32xi32, #linear>
    %7 = tt.broadcast %5 : tensor<4x1x!tt.ptr<f32>, #linear> -> tensor<4x32x!tt.ptr<f32>, #linear>
    %8 = tt.broadcast %6 : tensor<1x32xi32, #linear> -> tensor<4x32xi32, #linear>
    %9 = tt.addptr %7, %8 : tensor<4x32x!tt.ptr<f32>, #linear>, tensor<4x32xi32, #linear>
    %10 = tt.splat %arg2 : i32 -> tensor<4x1xi32, #linear>
    %11 = arith.cmpi slt, %2, %10 : tensor<4x1xi32, #linear>
    %12 = tt.splat %arg3 : i32 -> tensor<1x32xi32, #linear>
    %13 = arith.cmpi slt, %6, %12 : tensor<1x32xi32, #linear>
    %14 = tt.broadcast %11 : tensor<4x1xi1, #linear> -> tensor<4x32xi1, #linear>
    %15 = tt.broadcast %13 : tensor<1x32xi1, #linear> -> tensor<4x32xi1, #linear>
    %16 = arith.andi %14, %15 : tensor<4x32xi1, #linear>
    %17 = tt.load %9, %16, %cst_0 : tensor<4x32x!tt.ptr<f32>, #linear>
    %18 = "tt.reduce"(%17) <{axis = 1 : i32}> ({
    ^bb0(%arg4: f32, %arg5: f32):
      %23 = arith.addf %arg4, %arg5 : f32
      tt.reduce.return %23 : f32
    }) : (tensor<4x32xf32, #linear>) -> tensor<4xf32, #ttg.slice<{dim = 1, parent = #linear}>>
    %19 = tt.splat %arg1 : !tt.ptr<f32> -> tensor<4x!tt.ptr<f32>, #ttg.slice<{dim = 1, parent = #linear}>>
    %20 = tt.addptr %19, %0 : tensor<4x!tt.ptr<f32>, #ttg.slice<{dim = 1, parent = #linear}>>, tensor<4xi32, #ttg.slice<{dim = 1, parent = #linear}>>
    %21 = tt.splat %arg2 : i32 -> tensor<4xi32, #ttg.slice<{dim = 1, parent = #linear}>>
    %22 = arith.cmpi slt, %0, %21 : tensor<4xi32, #ttg.slice<{dim = 1, parent = #linear}>>
    tt.store %20, %18, %22 : tensor<4x!tt.ptr<f32>, #ttg.slice<{dim = 1, parent = #linear}>>
    tt.return
  }
}
