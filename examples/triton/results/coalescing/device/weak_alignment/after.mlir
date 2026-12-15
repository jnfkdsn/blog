#blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 32], warpsPerCTA = [4, 1], order = [1, 0]}>
#blocked1 = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [32, 1], warpsPerCTA = [1, 4], order = [0, 1]}>
#blocked2 = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [4, 8], warpsPerCTA = [4, 1], order = [1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:89", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @transpose_weak_alignment(%arg0: !tt.ptr<f32> {tt.divisibility = 4 : i32}, %arg1: !tt.ptr<f32> {tt.divisibility = 16 : i32}, %arg2: i32) {
    %0 = tt.get_program_id x : i32
    %c1024_i32 = arith.constant 1024 : i32
    %1 = arith.muli %0, %c1024_i32 : i32
    %2 = tt.addptr %arg0, %1 : !tt.ptr<f32>, i32
    %3 = tt.addptr %arg1, %1 : !tt.ptr<f32>, i32
    %4 = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked}>>
    %5 = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked}>>
    %6 = tt.expand_dims %4 {axis = 1 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked}>> -> tensor<32x1xi32, #blocked>
    %7 = tt.expand_dims %5 {axis = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked}>> -> tensor<1x32xi32, #blocked>
    %8 = tt.broadcast %6 : tensor<32x1xi32, #blocked> -> tensor<32x32xi32, #blocked>
    %9 = tt.broadcast %7 : tensor<1x32xi32, #blocked> -> tensor<32x32xi32, #blocked>
    %cst = arith.constant dense<32> : tensor<32x32xi32, #blocked>
    %10 = arith.muli %9, %cst : tensor<32x32xi32, #blocked>
    %11 = arith.addi %8, %10 : tensor<32x32xi32, #blocked>
    %12 = arith.muli %8, %cst : tensor<32x32xi32, #blocked>
    %13 = arith.addi %12, %9 : tensor<32x32xi32, #blocked>
    %14 = tt.splat %2 : !tt.ptr<f32> -> tensor<32x32x!tt.ptr<f32>, #blocked>
    %15 = tt.splat %3 : !tt.ptr<f32> -> tensor<32x32x!tt.ptr<f32>, #blocked>
    %16 = tt.addptr %14, %11 : tensor<32x32x!tt.ptr<f32>, #blocked>, tensor<32x32xi32, #blocked>
    %17 = tt.addptr %15, %13 : tensor<32x32x!tt.ptr<f32>, #blocked>, tensor<32x32xi32, #blocked>
    %18 = tt.splat %arg2 : i32 -> tensor<32x32xi32, #blocked>
    %19 = arith.cmpi slt, %9, %18 : tensor<32x32xi32, #blocked>
    %cst_0 = arith.constant dense<0.000000e+00> : tensor<32x32xf32, #blocked>
    %20 = ttg.convert_layout %16 : tensor<32x32x!tt.ptr<f32>, #blocked> -> tensor<32x32x!tt.ptr<f32>, #blocked1>
    %21 = ttg.convert_layout %19 : tensor<32x32xi1, #blocked> -> tensor<32x32xi1, #blocked1>
    %22 = ttg.convert_layout %cst_0 : tensor<32x32xf32, #blocked> -> tensor<32x32xf32, #blocked1>
    %23 = tt.load %20, %21, %22 : tensor<32x32x!tt.ptr<f32>, #blocked1>
    %24 = ttg.convert_layout %23 : tensor<32x32xf32, #blocked1> -> tensor<32x32xf32, #blocked>
    %25 = ttg.convert_layout %17 : tensor<32x32x!tt.ptr<f32>, #blocked> -> tensor<32x32x!tt.ptr<f32>, #blocked2>
    %26 = ttg.convert_layout %24 : tensor<32x32xf32, #blocked> -> tensor<32x32xf32, #blocked2>
    tt.store %25, %26 : tensor<32x32x!tt.ptr<f32>, #blocked2>
    tt.return
  }
}

