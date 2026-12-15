#blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [4, 8], warpsPerCTA = [1, 4], order = [1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:89", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @reduce_matrix(%arg0: !tt.ptr<f32>, %arg1: !tt.ptr<f32>, %arg2: i32, %arg3: i32) attributes {noinline = false} {
    %cst = arith.constant dense<32> : tensor<4x1xi32, #blocked>
    %cst_0 = arith.constant dense<0.000000e+00> : tensor<4x32xf32, #blocked>
    %0 = tt.make_range {end = 4 : i32, start = 0 : i32} : tensor<4xi32, #ttg.slice<{dim = 1, parent = #blocked}>>
    %1 = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked}>>
    %2 = tt.expand_dims %0 {axis = 1 : i32} : tensor<4xi32, #ttg.slice<{dim = 1, parent = #blocked}>> -> tensor<4x1xi32, #blocked>
    %3 = arith.muli %2, %cst : tensor<4x1xi32, #blocked>
    %4 = tt.splat %arg0 : !tt.ptr<f32> -> tensor<4x1x!tt.ptr<f32>, #blocked>
    %5 = tt.addptr %4, %3 : tensor<4x1x!tt.ptr<f32>, #blocked>, tensor<4x1xi32, #blocked>
    %6 = tt.expand_dims %1 {axis = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked}>> -> tensor<1x32xi32, #blocked>
    %7 = tt.broadcast %5 : tensor<4x1x!tt.ptr<f32>, #blocked> -> tensor<4x32x!tt.ptr<f32>, #blocked>
    %8 = tt.broadcast %6 : tensor<1x32xi32, #blocked> -> tensor<4x32xi32, #blocked>
    %9 = tt.addptr %7, %8 : tensor<4x32x!tt.ptr<f32>, #blocked>, tensor<4x32xi32, #blocked>
    %10 = tt.splat %arg2 : i32 -> tensor<4x1xi32, #blocked>
    %11 = arith.cmpi slt, %2, %10 : tensor<4x1xi32, #blocked>
    %12 = tt.splat %arg3 : i32 -> tensor<1x32xi32, #blocked>
    %13 = arith.cmpi slt, %6, %12 : tensor<1x32xi32, #blocked>
    %14 = tt.broadcast %11 : tensor<4x1xi1, #blocked> -> tensor<4x32xi1, #blocked>
    %15 = tt.broadcast %13 : tensor<1x32xi1, #blocked> -> tensor<4x32xi1, #blocked>
    %16 = arith.andi %14, %15 : tensor<4x32xi1, #blocked>
    %17 = tt.load %9, %16, %cst_0 : tensor<4x32x!tt.ptr<f32>, #blocked>
    %18 = "tt.reduce"(%17) <{axis = 0 : i32}> ({
    ^bb0(%arg4: f32, %arg5: f32):
      %23 = arith.addf %arg4, %arg5 : f32
      tt.reduce.return %23 : f32
    }) : (tensor<4x32xf32, #blocked>) -> tensor<32xf32, #ttg.slice<{dim = 0, parent = #blocked}>>
    %19 = tt.splat %arg1 : !tt.ptr<f32> -> tensor<32x!tt.ptr<f32>, #ttg.slice<{dim = 0, parent = #blocked}>>
    %20 = tt.addptr %19, %1 : tensor<32x!tt.ptr<f32>, #ttg.slice<{dim = 0, parent = #blocked}>>, tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked}>>
    %21 = tt.splat %arg3 : i32 -> tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked}>>
    %22 = arith.cmpi slt, %1, %21 : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked}>>
    tt.store %20, %18, %22 : tensor<32x!tt.ptr<f32>, #ttg.slice<{dim = 0, parent = #blocked}>>
    tt.return
  }
}
