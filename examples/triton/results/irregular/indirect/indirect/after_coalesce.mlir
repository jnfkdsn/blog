#blocked = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
#blocked1 = #ttg.blocked<{sizePerThread = [4], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:89", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @indirect(%arg0: !tt.ptr<f32> {tt.divisibility = 16 : i32}, %arg1: !tt.ptr<i32> {tt.divisibility = 16 : i32}, %arg2: !tt.ptr<f32> {tt.divisibility = 16 : i32}) attributes {noinline = false} {
    %cst = arith.constant dense<0.000000e+00> : tensor<512xf32, #blocked>
    %cst_0 = arith.constant dense<0> : tensor<512xi32, #blocked>
    %cst_1 = arith.constant dense<8192> : tensor<512xi32, #blocked>
    %c512_i32 = arith.constant 512 : i32
    %0 = tt.get_program_id x : i32
    %1 = arith.muli %0, %c512_i32 : i32
    %2 = tt.make_range {end = 512 : i32, start = 0 : i32} : tensor<512xi32, #blocked>
    %3 = tt.splat %1 : i32 -> tensor<512xi32, #blocked>
    %4 = arith.addi %3, %2 : tensor<512xi32, #blocked>
    %5 = tt.splat %arg1 : !tt.ptr<i32> -> tensor<512x!tt.ptr<i32>, #blocked>
    %6 = tt.addptr %5, %4 : tensor<512x!tt.ptr<i32>, #blocked>, tensor<512xi32, #blocked>
    %7 = arith.cmpi slt, %4, %cst_1 : tensor<512xi32, #blocked>
    %8 = ttg.convert_layout %6 : tensor<512x!tt.ptr<i32>, #blocked> -> tensor<512x!tt.ptr<i32>, #blocked1>
    %9 = ttg.convert_layout %7 : tensor<512xi1, #blocked> -> tensor<512xi1, #blocked1>
    %10 = ttg.convert_layout %cst_0 : tensor<512xi32, #blocked> -> tensor<512xi32, #blocked1>
    %11 = tt.load %8, %9, %10 : tensor<512x!tt.ptr<i32>, #blocked1>
    %12 = ttg.convert_layout %11 : tensor<512xi32, #blocked1> -> tensor<512xi32, #blocked>
    %13 = arith.extsi %12 : tensor<512xi32, #blocked> to tensor<512xi64, #blocked>
    %14 = tt.splat %arg0 : !tt.ptr<f32> -> tensor<512x!tt.ptr<f32>, #blocked>
    %15 = tt.addptr %14, %13 : tensor<512x!tt.ptr<f32>, #blocked>, tensor<512xi64, #blocked>
    %16 = ttg.convert_layout %15 : tensor<512x!tt.ptr<f32>, #blocked> -> tensor<512x!tt.ptr<f32>, #blocked1>
    %17 = ttg.convert_layout %7 : tensor<512xi1, #blocked> -> tensor<512xi1, #blocked1>
    %18 = ttg.convert_layout %cst : tensor<512xf32, #blocked> -> tensor<512xf32, #blocked1>
    %19 = tt.load %16, %17, %18 : tensor<512x!tt.ptr<f32>, #blocked1>
    %20 = ttg.convert_layout %19 : tensor<512xf32, #blocked1> -> tensor<512xf32, #blocked>
    %21 = tt.splat %arg2 : !tt.ptr<f32> -> tensor<512x!tt.ptr<f32>, #blocked>
    %22 = tt.addptr %21, %4 : tensor<512x!tt.ptr<f32>, #blocked>, tensor<512xi32, #blocked>
    %23 = ttg.convert_layout %22 : tensor<512x!tt.ptr<f32>, #blocked> -> tensor<512x!tt.ptr<f32>, #blocked1>
    %24 = ttg.convert_layout %20 : tensor<512xf32, #blocked> -> tensor<512xf32, #blocked1>
    %25 = ttg.convert_layout %7 : tensor<512xi1, #blocked> -> tensor<512xi1, #blocked1>
    tt.store %23, %24, %25 : tensor<512x!tt.ptr<f32>, #blocked1>
    tt.return
  }
}

