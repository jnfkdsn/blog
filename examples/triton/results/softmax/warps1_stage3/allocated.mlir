#blocked = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [1], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, ttg.shared = 0 : i32, ttg.target = "cuda:89", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @softmax_stage(%arg0: !tt.ptr<f32>, %arg1: !tt.ptr<f32>, %arg2: !tt.ptr<i32>, %arg3: !tt.ptr<f32>, %arg4: !tt.ptr<f32>, %arg5: !tt.ptr<f32>) attributes {noinline = false} {
    %c1000_i32 = arith.constant 1000 : i32
    %cst = arith.constant dense<1000> : tensor<1024xi32, #blocked>
    %cst_0 = arith.constant dense<0.000000e+00> : tensor<1024xf32, #blocked>
    %0 = tt.get_program_id x : i32
    %1 = tt.make_range {end = 1024 : i32, start = 0 : i32} : tensor<1024xi32, #blocked>
    %2 = arith.muli %0, %c1000_i32 : i32
    %3 = tt.addptr %arg5, %2 : !tt.ptr<f32>, i32
    %4 = tt.splat %3 : !tt.ptr<f32> -> tensor<1024x!tt.ptr<f32>, #blocked>
    %5 = tt.addptr %4, %1 : tensor<1024x!tt.ptr<f32>, #blocked>, tensor<1024xi32, #blocked>
    %6 = arith.cmpi slt, %1, %cst : tensor<1024xi32, #blocked>
    %7 = tt.load %5, %6, %cst_0 : tensor<1024x!tt.ptr<f32>, #blocked>
    %8 = tt.addptr %arg4, %0 : !tt.ptr<f32>, i32
    %9 = tt.load %8 : !tt.ptr<f32>
    %10 = tt.addptr %arg1, %2 : !tt.ptr<f32>, i32
    %11 = tt.splat %10 : !tt.ptr<f32> -> tensor<1024x!tt.ptr<f32>, #blocked>
    %12 = tt.addptr %11, %1 : tensor<1024x!tt.ptr<f32>, #blocked>, tensor<1024xi32, #blocked>
    %13 = tt.splat %9 : f32 -> tensor<1024xf32, #blocked>
    %14 = arith.divf %7, %13 : tensor<1024xf32, #blocked>
    tt.store %12, %14, %6 : tensor<1024x!tt.ptr<f32>, #blocked>
    tt.return
  }
}

