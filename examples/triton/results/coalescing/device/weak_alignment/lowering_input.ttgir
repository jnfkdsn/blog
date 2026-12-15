#blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [32, 1], warpsPerCTA = [1, 4], order = [0, 1]}>
#blocked1 = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [4, 8], warpsPerCTA = [4, 1], order = [1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:89", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @transpose_weak_alignment(%arg0: !tt.ptr<f32> {tt.divisibility = 4 : i32}, %arg1: !tt.ptr<f32> {tt.divisibility = 16 : i32}, %arg2: i32) {
    %c1024_i32 = arith.constant 1024 : i32
    %cst = arith.constant dense<0.000000e+00> : tensor<32x32xf32, #blocked>
    %cst_0 = arith.constant dense<32> : tensor<32x32xi32, #blocked>
    %cst_1 = arith.constant dense<32> : tensor<32x32xi32, #blocked1>
    %0 = tt.get_program_id x : i32
    %1 = arith.muli %0, %c1024_i32 : i32
    %2 = tt.addptr %arg0, %1 : !tt.ptr<f32>, i32
    %3 = tt.addptr %arg1, %1 : !tt.ptr<f32>, i32
    %4 = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked}>>
    %5 = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked1}>>
    %6 = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked}>>
    %7 = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked1}>>
    %8 = tt.expand_dims %4 {axis = 1 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked}>> -> tensor<32x1xi32, #blocked>
    %9 = tt.expand_dims %5 {axis = 1 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked1}>> -> tensor<32x1xi32, #blocked1>
    %10 = tt.expand_dims %6 {axis = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked}>> -> tensor<1x32xi32, #blocked>
    %11 = tt.expand_dims %7 {axis = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked1}>> -> tensor<1x32xi32, #blocked1>
    %12 = tt.broadcast %8 : tensor<32x1xi32, #blocked> -> tensor<32x32xi32, #blocked>
    %13 = tt.broadcast %9 : tensor<32x1xi32, #blocked1> -> tensor<32x32xi32, #blocked1>
    %14 = tt.broadcast %10 : tensor<1x32xi32, #blocked> -> tensor<32x32xi32, #blocked>
    %15 = tt.broadcast %11 : tensor<1x32xi32, #blocked1> -> tensor<32x32xi32, #blocked1>
    %16 = arith.muli %14, %cst_0 : tensor<32x32xi32, #blocked>
    %17 = arith.addi %12, %16 : tensor<32x32xi32, #blocked>
    %18 = arith.muli %13, %cst_1 : tensor<32x32xi32, #blocked1>
    %19 = arith.addi %18, %15 : tensor<32x32xi32, #blocked1>
    %20 = tt.splat %2 : !tt.ptr<f32> -> tensor<32x32x!tt.ptr<f32>, #blocked>
    %21 = tt.splat %3 : !tt.ptr<f32> -> tensor<32x32x!tt.ptr<f32>, #blocked1>
    %22 = tt.addptr %20, %17 : tensor<32x32x!tt.ptr<f32>, #blocked>, tensor<32x32xi32, #blocked>
    %23 = tt.addptr %21, %19 : tensor<32x32x!tt.ptr<f32>, #blocked1>, tensor<32x32xi32, #blocked1>
    %24 = tt.splat %arg2 : i32 -> tensor<32x32xi32, #blocked>
    %25 = arith.cmpi slt, %14, %24 : tensor<32x32xi32, #blocked>
    %26 = tt.load %22, %25, %cst : tensor<32x32x!tt.ptr<f32>, #blocked>
    %27 = ttg.convert_layout %26 : tensor<32x32xf32, #blocked> -> tensor<32x32xf32, #blocked1>
    tt.store %23, %27 : tensor<32x32x!tt.ptr<f32>, #blocked1>
    tt.return
  }
}

