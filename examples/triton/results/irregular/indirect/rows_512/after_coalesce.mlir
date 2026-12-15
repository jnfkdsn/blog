#blocked = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
#blocked1 = #ttg.blocked<{sizePerThread = [4], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:89", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @rows(%arg0: !tt.ptr<f32> {tt.divisibility = 16 : i32}, %arg1: !tt.ptr<i32> {tt.divisibility = 16 : i32}, %arg2: !tt.ptr<f32> {tt.divisibility = 16 : i32}) attributes {noinline = false} {
    %cst = arith.constant dense<0.000000e+00> : tensor<512xf32, #blocked>
    %cst_0 = arith.constant dense<512> : tensor<512xi32, #blocked>
    %c512_i64 = arith.constant 512 : i64
    %c512_i32 = arith.constant 512 : i32
    %0 = tt.get_program_id x : i32
    %1 = tt.addptr %arg1, %0 : !tt.ptr<i32>, i32
    %2 = tt.load %1 : !tt.ptr<i32>
    %3 = arith.extsi %2 : i32 to i64
    %4 = tt.make_range {end = 512 : i32, start = 0 : i32} : tensor<512xi32, #blocked>
    %5 = arith.muli %3, %c512_i64 : i64
    %6 = tt.addptr %arg0, %5 : !tt.ptr<f32>, i64
    %7 = tt.splat %6 : !tt.ptr<f32> -> tensor<512x!tt.ptr<f32>, #blocked>
    %8 = tt.addptr %7, %4 : tensor<512x!tt.ptr<f32>, #blocked>, tensor<512xi32, #blocked>
    %9 = arith.cmpi slt, %4, %cst_0 : tensor<512xi32, #blocked>
    %10 = ttg.convert_layout %8 : tensor<512x!tt.ptr<f32>, #blocked> -> tensor<512x!tt.ptr<f32>, #blocked1>
    %11 = ttg.convert_layout %9 : tensor<512xi1, #blocked> -> tensor<512xi1, #blocked1>
    %12 = ttg.convert_layout %cst : tensor<512xf32, #blocked> -> tensor<512xf32, #blocked1>
    %13 = tt.load %10, %11, %12 : tensor<512x!tt.ptr<f32>, #blocked1>
    %14 = ttg.convert_layout %13 : tensor<512xf32, #blocked1> -> tensor<512xf32, #blocked>
    %15 = arith.muli %0, %c512_i32 : i32
    %16 = tt.addptr %arg2, %15 : !tt.ptr<f32>, i32
    %17 = tt.splat %16 : !tt.ptr<f32> -> tensor<512x!tt.ptr<f32>, #blocked>
    %18 = tt.addptr %17, %4 : tensor<512x!tt.ptr<f32>, #blocked>, tensor<512xi32, #blocked>
    %19 = ttg.convert_layout %18 : tensor<512x!tt.ptr<f32>, #blocked> -> tensor<512x!tt.ptr<f32>, #blocked1>
    %20 = ttg.convert_layout %14 : tensor<512xf32, #blocked> -> tensor<512xf32, #blocked1>
    %21 = ttg.convert_layout %9 : tensor<512xi1, #blocked> -> tensor<512xi1, #blocked1>
    tt.store %19, %20, %21 : tensor<512x!tt.ptr<f32>, #blocked1>
    tt.return
  }
}

